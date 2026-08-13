import numpy as np

from scipy.sparse.linalg import LinearOperator

from core import constant as CONST
from core.precision import resolve_precision

try:
    from cupyx.scipy.sparse.linalg import LinearOperator as CuPyLinearOperator
except ImportError:  # pragma: no cover - cupy is optional
    CuPyLinearOperator = None


class EnsembleYzWCO6:
    """
    Ensemble of W(CO)6 and W(*CO)6 molecules on a yz plane.

    W(CO)6 and W(*CO)6 have vibrational frequencies of 1980 cm^-1 and
    1938 cm^-1, respectively.  The reduced masses are 6.86 amu and 7.17 amu.
    Each molecule contributes three orthogonal dipole-active oscillators at
    the same position.  The three dipole vectors are randomly rotated as a
    rigid orthonormal frame for each molecule.

    Parameters
    ----------
    dimensions : np.ndarray
        Simulation-box dimensions with shape (3,), ordered as x, y, z.
    compositions : np.ndarray or list
        Number of W(CO)6 and W(*CO)6 molecules, respectively.
    x_coordinate : float, optional
        Fixed x coordinate of the yz molecular plane.  If None, use Lx / 2.
    dipole_moment : float, optional
        Transition dipole magnitude in Debye.
    frequency_disorder_std_cm : float, optional
        Standard deviation of molecule-level frequency disorder in cm^-1.
        Each molecule receives one normal-distributed frequency shift that is
        shared by its three dipole-active oscillators.  The default 0.0 keeps
        the bare species frequencies unchanged.
    random_seed : int, optional
        Random seed used for random positions, dipole rotations, and frequency
        disorder.

    Attributes
    ----------
    species : tuple of str
        Species labels ordered consistently with ``compositions``.
    frequencies_cm : np.ndarray
        Bare vibrational frequencies for each species in cm^-1.
    reduced_masses_amu : np.ndarray
        Reduced masses for each species in atomic mass units.
    dimensions : np.ndarray
        Simulation-box dimensions with shape (3,), ordered as x, y, z.
    Lx, Ly, Lz : float
        Simulation-box side lengths along x, y, and z.
    compositions : np.ndarray
        Molecule counts for W(CO)6 and W(*CO)6.
    N_molecule : int
        Total number of molecules in the ensemble.
    rng : numpy.random.Generator
        Random-number generator used for positions and dipole orientations.
    dipole_moment_debye : float
        Transition dipole magnitude in Debye.
    scaled_molecule_positions : np.ndarray
        Scaled molecule-center coordinates with shape ``(N_molecule, 3)``.
    molecule_species : np.ndarray
        Species index for each molecule.
    molecule_frequencies_cm : np.ndarray
        Disordered molecule frequencies in cm^-1 with shape ``(N_molecule,)``.
    frequency_offsets_cm : np.ndarray
        Molecule-level frequency shifts in cm^-1 with shape ``(N_molecule,)``.
    frequencies : np.ndarray
        Oscillator frequencies in atomic units, repeated three times per
        molecule.
    masses : np.ndarray
        Oscillator masses in atomic units, repeated three times per molecule.
    pinning : np.ndarray
        Harmonic pinning constants ``masses * frequencies**2``.
    u : np.ndarray
        Unit dipole directions with shape ``(3 * N_molecule, 3)``.
    dipole_moments : np.ndarray
        Transition dipole magnitudes for each oscillator.
    """

    species = ("WCO6", "W13CO6")

    # frequency and mass of the corresponding molecular species
    frequencies_cm = np.array([1980.0, 1938.0])
    reduced_masses_amu = np.array([6.86, 7.17])

    def __init__(
        self,
        dimensions,
        compositions,
        x_coordinate=None,
        dipole_moment=1.0,
        frequency_disorder_std_cm=0.0,
        random_seed=None,
        dtype=np.complex128,
    ):
        self.precision = resolve_precision(dtype)
        self.real_dtype = self.precision.real_dtype
        self.complex_dtype = self.precision.complex_dtype
        self.dtype = self.complex_dtype
        dimensions = np.asarray(dimensions, dtype=self.real_dtype)
        if dimensions.shape != (3,):
            raise ValueError("dimensions must have shape (3,)")
        if np.any(dimensions <= 0):
            raise ValueError("dimensions must be positive")
        self.dimensions = dimensions
        self.Lx, self.Ly, self.Lz = dimensions

        compositions = np.asarray(compositions, dtype=int)
        if compositions.shape != (2,):
            raise ValueError("compositions must contain [n_WCO6, n_W13CO6]")
        if np.any(compositions < 0):
            raise ValueError("compositions cannot contain negative counts")
        if np.sum(compositions) < 1:
            raise ValueError("at least one molecule is required")
        self.compositions = compositions
        self.N_molecule = int(np.sum(compositions))
        self.rng = np.random.default_rng(seed=random_seed)

        if x_coordinate is None:
            x_coordinate = self.Lx * 0.5 # self.rng.uniform(low=0, high=1)
        x_coordinate = float(x_coordinate)
        if x_coordinate < 0 or x_coordinate > self.Lx:
            raise ValueError("x_coordinate must lie inside the simulation box")

        # Center the simulation box at the origin and convert each coordinate
        # to a dimensionless phase in approximately [-pi, pi].  The small
        # padding keeps a coordinate on the upper box boundary below +pi.
        self._position_ref = 0.5 * self.dimensions

        # position scaling factor position_scale = 2π / (L * (1 + 1e-12))
        self._position_scale = 2.0 * np.pi / (self.dimensions * (1.0 + 1e-12))

        # scaling x position 
        self._scaled_x_coordinate = self._scale_positions(
            np.array([[x_coordinate, 0.0, 0.0]], dtype=self.real_dtype)
        )[0, 0]

        self.dipole_moment_debye = float(dipole_moment)
        if self.dipole_moment_debye < 0:
            raise ValueError("dipole_moment cannot be negative")

        self.frequency_disorder_std_cm = float(frequency_disorder_std_cm)
        if self.frequency_disorder_std_cm < 0:
            raise ValueError("frequency_disorder_std_cm cannot be negative")

        self.scaled_molecule_positions = self._generate_random_yz_positions()

        # index 0 for  W(CO)6  and index 1 for W(*CO)6
        # [0 ... 0 1 ... 1] based on compositions input
        self.molecule_species = np.repeat(np.arange(2), compositions)

        # get molecular frequencies array (with disorder added if need)
        self.molecule_frequencies_cm = self._generate_molecule_frequencies_cm()
        # get molecular disorder 
        self.frequency_offsets_cm = (
            self.molecule_frequencies_cm - self.frequencies_cm[self.molecule_species]
        )

        # repeat [w1 w2 w3 ...] -> [w1 w1 w1 w2 w2 w2 w3 w3 w3 ...]
        # since each molecules will have 3 dipoles
        self.frequencies = np.repeat(
            CONST.convert_wavenumber(self.molecule_frequencies_cm),
            3,
        ).astype(self.real_dtype, copy=False)
        # similar for the mass
        self.masses = np.repeat(
            CONST.convert_mass(self.reduced_masses_amu[self.molecule_species]),
            3,
        ).astype(self.real_dtype, copy=False)
        # get the pre-factor of position in the HO Hamiltonian m * w^2
        self.pinning = self.masses * self.frequencies**2

        self._scaled_R = np.repeat(self.scaled_molecule_positions, 3, axis=0)
        self.u = self._generate_dipole_directions().astype(self.real_dtype, copy=False)
        self.dipole_moments = np.full(
            len(self), self.dipole_moment_debye, dtype=self.real_dtype
        )

    def __len__(self):
        return len(self.masses)

    def _generate_random_yz_positions(self):
        """
        Generate random positions y and z coordinates, given fixed x
        """
        return np.column_stack(
            [
                np.full(self.N_molecule, self._scaled_x_coordinate),
                self.rng.uniform(
                    -0.5 * self.Ly * self._position_scale[1],
                    0.5 * self.Ly * self._position_scale[1],
                    size=self.N_molecule,
                ),
                self.rng.uniform(
                    -0.5 * self.Lz * self._position_scale[2],
                    0.5 * self.Lz * self._position_scale[2],
                    size=self.N_molecule,
                ),
            ]
        ).astype(self.real_dtype, copy=False)

    def _generate_molecule_frequencies_cm(self):
        # self.molecules_species = [0 ... 0 1 ... 1]
        # No. of 0 == No. of W(CO)6, etc.
        # get array [w1 ... w1 w2 ... w2]
        # w1 = vib. freq. of W(CO)6, w2 = of W(*CO)6
        frequencies_cm = np.asarray(
            self.frequencies_cm[self.molecule_species],
            dtype=self.real_dtype,
        )
        if self.frequency_disorder_std_cm == 0.0:
            return frequencies_cm

        # sample the standard deviation of the frequency 
        # acoording to the input frequency STD
        offsets_cm = self.rng.normal(
            loc=0.0,
            scale=self.frequency_disorder_std_cm,
            size=self.N_molecule,
        )
        frequencies_cm = frequencies_cm + offsets_cm
        if np.any(frequencies_cm <= 0):
            raise ValueError("frequency disorder produced non-positive frequencies")
        return frequencies_cm

    def _scale_positions(self, positions):
        """
        Scale the position to [-pi, pi] by mapping x -> 2 * pi * (x - L/2) / L
        """ 
        positions = np.asarray(positions, dtype=self.real_dtype)
        return (positions - self._position_ref[None, :]) * self._position_scale[None, :]

    def scaled_to_original_positions(self, scaled_positions=None):
        if scaled_positions is None:
            scaled_positions = self.scaled_molecule_positions
        scaled_positions = np.asarray(scaled_positions, dtype=self.real_dtype)
        return scaled_positions / self._position_scale[None, :] + self._position_ref[None, :]

    @property
    def x_coordinate(self):
        scaled = np.array(
            [[self._scaled_x_coordinate, 0.0, 0.0]], dtype=self.real_dtype
        )
        return float(self.scaled_to_original_positions(scaled)[0, 0])

    @property
    def molecule_positions(self):
        return self.scaled_to_original_positions()

    @property
    def R(self):
        return self.scaled_to_original_positions(self._scaled_R)

    def scaled_atom_positions(self):
        return self._scaled_R.copy()

    def _random_rotation_matrix(self):
        matrix = self.rng.normal(size=(3, 3))
        q, r = np.linalg.qr(matrix)
        signs = np.sign(np.diag(r))
        signs[signs == 0.0] = 1.0
        q = q * signs
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1.0
        return q

    def _generate_dipole_directions(self):
        rotations = np.stack(
            [self._random_rotation_matrix() for _ in range(self.N_molecule)],
            axis=0,
        )
        return rotations.transpose(0, 2, 1).reshape(3 * self.N_molecule, 3)

    def atom_positions(self):
        return self.R.copy()

    def get_hessian(self, form, dtype=np.complex64, backend="numpy"):
        if form == "matrix":
            return generate_hessian_matrix(
                frequencies=self.frequencies,
                masses=self.masses,
                dtype=dtype,
            )
        if form == "operator":
            return EnsembleWCO6Hessian(
                frequencies=self.frequencies,
                masses=self.masses,
                dtype=dtype,
                backend=backend,
            )
        raise ValueError(f"Unsupported Hessian form: {form}")


class EnsembleWCO6(EnsembleYzWCO6):
    """Backward-compatible name for the W(CO)6 yz-plane ensemble."""


def generate_hessian_matrix(frequencies, masses, dtype=np.complex64):
    frequencies = np.asarray(frequencies)
    masses = np.asarray(masses)
    if frequencies.shape != masses.shape:
        raise ValueError("frequencies and masses must have the same shape")

    diagonal = np.hstack([masses * frequencies**2, 1.0 / masses])
    return np.diag(diagonal).astype(dtype, copy=False)


class EnsembleWCO6HessianMixin:
    def _init_ensemble_data(self, frequencies, masses, dtype):
        xp = self.xp
        real_dtype = resolve_precision(dtype).real_dtype
        frequencies = xp.asarray(frequencies, dtype=real_dtype)
        masses = xp.asarray(masses, dtype=real_dtype)
        if frequencies.shape != masses.shape:
            raise ValueError("frequencies and masses must have the same shape")

        self.N_half = len(masses)
        self.frequencies = frequencies
        self.masses = masses
        self.pinning = masses * frequencies**2

    def _matvec(self, x):
        x = self.xp.asarray(x)
        input_was_column = x.ndim == 2 and x.shape[1] == 1
        if input_was_column:
            x = x[:, 0]
        elif x.ndim != 1:
            raise ValueError(
                "EnsembleWCO6Hessian._matvec expects a one-dimensional vector "
                f"or a single-column vector, got shape {x.shape}."
            )
        if x.shape[0] != self.shape[1]:
            raise ValueError(
                "EnsembleWCO6Hessian._matvec received a vector with "
                f"incompatible length {x.shape[0]}; expected {self.shape[1]}."
            )

        result = self._matmat(x[:, None])[:, 0]
        if input_was_column:
            return result[:, None]
        return result

    def _matmat(self, X):
        X = self.xp.asarray(X)
        if X.ndim != 2:
            raise ValueError(
                "EnsembleWCO6Hessian._matmat expects a 2D array, "
                f"got shape {X.shape}."
            )
        if X.shape[0] != self.shape[1]:
            raise ValueError(
                "EnsembleWCO6Hessian._matmat received an array with "
                f"incompatible row count {X.shape[0]}; expected {self.shape[1]}."
            )

        q = X[: self.N_half, :]
        p = X[self.N_half :, :]
        return self.xp.vstack(
            [
                self.pinning[:, None] * q,
                (1.0 / self.masses)[:, None] * p,
            ]
        ).astype(self.dtype, copy=False)

    def _rmatvec(self, x):
        return self._matvec(x)

    def _rmatmat(self, X):
        return self._matmat(X)


class EnsembleWCO6HessianCPU(EnsembleWCO6HessianMixin, LinearOperator):
    def __init__(self, frequencies, masses, dtype=np.complex64):
        self.xp = np
        self._init_ensemble_data(frequencies, masses, dtype)
        self.dtype = dtype
        super().__init__(shape=(2 * self.N_half, 2 * self.N_half), dtype=dtype)


class EnsembleWCO6HessianGPU(
    EnsembleWCO6HessianMixin,
    CuPyLinearOperator if CuPyLinearOperator is not None else LinearOperator,
):
    def __init__(self, frequencies, masses, dtype=np.complex64):
        if CuPyLinearOperator is None:
            raise ImportError("cupy/cupyx is required for EnsembleWCO6HessianGPU")

        import cupy as cp

        self.xp = cp
        self._init_ensemble_data(frequencies, masses, dtype)
        self.dtype = dtype
        super().__init__(shape=(2 * self.N_half, 2 * self.N_half), dtype=dtype)


def EnsembleWCO6Hessian(frequencies, masses, dtype=np.complex64, backend="numpy"):
    if backend == "numpy":
        return EnsembleWCO6HessianCPU(
            frequencies=frequencies,
            masses=masses,
            dtype=dtype,
        )
    if backend == "cupy":
        return EnsembleWCO6HessianGPU(
            frequencies=frequencies,
            masses=masses,
            dtype=dtype,
        )
    raise ValueError("backend must be either 'numpy' or 'cupy'")
