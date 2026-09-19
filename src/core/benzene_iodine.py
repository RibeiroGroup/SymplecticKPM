"""Benzene + iodine <-> benzene–iodine molecular ensembles for HKPM.

Box lengths and oscillator arrays use atomic units. Mode-selection thresholds
use Gaussian units: cm^-1, dipole strength in 10^-40 esu^2 cm^2, and IR
intensity in km/mol. All species data (including inactive modes, electronic
energies, masses and rotational constants) remain available for thermodynamics.
"""

from copy import deepcopy
from pathlib import Path
import re

import numpy as np
from scipy.constants import Avogadro

from core.constant import a0, convert_wavenumber, convert_mass, convert_dipole
from core.precision import resolve_precision
from core.molecules import EnsembleWCO6Hessian, generate_hessian_matrix

DATA_DIRECTORY = Path(__file__).resolve().parent / "data" / "benzene_iodine"
GAUSSIAN_OUTPUT_PATHS = dict(zip(
    ("B", "I", "BI"),
    (DATA_DIRECTORY / name for name in ("benzenef.out", "iodine.out", "bzcomplexf.out")),
))


def read_gaussian_out(path):
    """Read a Gaussian harmonic-frequency output, retaining its final SCF energy.

    Missing transition vectors are allowed only when every mode is IR-dark
    (as in the bundled homonuclear iodine output).
    """
    number = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][-+]?\d+)?"

    def numbers(text):
        return [float(v.replace("D", "E").replace("d", "e"))
                for v in re.findall(number, text)]

    arrays = {key: [] for key in ("frequency", "intensity", "reduced_mass",
                                  "dipole_strength", "dipole_moment")}
    markers = {"Frequencies": "frequency", "IR Inten": "intensity",
               "Red. masses": "reduced_mass", "Dip. str.": "dipole_strength"}
    result = {}
    electric = None
    for line in Path(path).read_text().splitlines():
        if "SCF Done:" in line:
            result["energy"] = numbers(line.split("=", 1)[1])[0]
        for marker, key in markers.items():
            if marker in line and "--" in line:
                arrays[key].extend(numbers(line.split("--", 1)[1]))
        if "Electric dipole transition moment" in line:
            arrays["dipole_moment"].append(numbers(line.split(":", 1)[1]))
        if "Rotational temperature" in line:
            result["rotational_temperature"] = np.array(numbers(line.split(")", 1)[1]))
        if "Rotational symmetry number" in line:
            result["rotational_symmetry_number"] = numbers(line)[0]
        if "Molecular mass" in line:
            result["molecular_mass"] = numbers(line)[0]
        if "Electric dipole moment (dipole orientation)" in line:
            electric = {}
        elif electric is not None:
            fields = line.split()
            if fields and fields[0] in ("x", "y", "z"):
                electric[fields[0]] = numbers(fields[1])[0]
                if len(electric) == 3:
                    result["electric_dipole"] = np.array([electric[k] for k in "xyz"])
                    electric = None
    n = len(arrays["frequency"])
    for key in ("frequency", "intensity", "reduced_mass", "dipole_strength"):
        arrays[key] = np.asarray(arrays[key], dtype=float)
        if not n or arrays[key].shape != (n,):
            raise ValueError(f"{path}: missing or inconsistent {key} data")
    if not arrays["dipole_moment"] and np.all(arrays["dipole_strength"] == 0):
        arrays["dipole_moment"] = np.zeros((n, 3))
    arrays["dipole_moment"] = np.asarray(arrays["dipole_moment"], dtype=float)
    if arrays["dipole_moment"].shape != (n, 3):
        raise ValueError(f"{path}: missing or inconsistent transition dipoles")
    for key in ("energy", "rotational_temperature", "rotational_symmetry_number", "molecular_mass"):
        if key not in result:
            raise ValueError(f"{path}: missing {key}")
    result.update(arrays)
    return result


def convert_data(raw_data):

    data = deepcopy(raw_data)
    data.update({
        "energy": raw_data['energy']
        }) #convert to Hartree

    data.update({
        "frequency": convert_wavenumber(raw_data['frequency'])
        }) #convert to (time a.u)^-1

    data.update({
        "reduced_mass": convert_mass(raw_data['reduced_mass'])
        }) #convert to (mass a.u.)

    data.update({
        "dipole_moment": convert_dipole(raw_data['dipole_moment'])
        }) #convert to e.a_0 (dipole a.u.)

    dipstr = np.array(raw_data['dipole_strength'])
    data.update({
        "dipole_strength": convert_dipole(np.sqrt(dipstr))**2
        }) #convert to (e.a_0)^2

    data.update({
        "molecular_mass": convert_mass(raw_data['molecular_mass'])
        }) #convert to (mass a.u.), caution big number

    return data


class EnsembleBenzeneIodine:
    """Mixture of B (benzene), I (I2), and BI (benzene–I2).

    ``dimensions`` contains three positive box lengths in bohr.
    ``compositions`` maps species labels to nonnegative integer molecule counts.
    Positions are uniform in the box; ``x_coordinate`` optionally fixes a yz
    plane. Each molecule receives one rigid random rotation shared by its modes.
    ``randomize=False`` places molecules at the origin with identity rotations
    (or at the specified x plane). ``random_seed=0`` is a valid seed.

    ``len(ensemble)`` counts active oscillators, while ``N_molecule`` includes
    inactive species. ``oscillator_molecule`` and ``oscillator_species`` map
    oscillators to molecule indices and species indices in ``species``.
    ``dipole_moments`` contains transition magnitudes in atomic units and ``u``
    contains unit directions. HKPM's Hessian takes ``coupling_strength``
    separately; it does not automatically use these transition magnitudes.
    Hessians use canonical ordering [all coordinates, all momenta].

    Example::

        matter = EnsembleBenzeneIodine(
            dimensions=[7000, 9000, 11000], compositions={"B": 2, "I": 2, "BI": 3},
            active_frequency=3105, frequency_span=10, random_seed=0,
        )
        H = matter.get_hessian("operator")
    """

    species = ("B", "I", "BI")

    def __init__(self, dimensions, compositions, gaussian_output_path=None,
                 active_frequency=None, frequency_cutoff=0, frequency_span=10,
                 dipole_threshold=0, intensity_threshold=0, x_coordinate=None,
                 randomize=True, random_seed=None, dtype=np.complex128):
        self.precision = resolve_precision(dtype)
        self.real_dtype = self.precision.real_dtype
        self.complex_dtype = self.precision.complex_dtype
        self.dtype = self.complex_dtype
        self.dimensions = np.asarray(dimensions, dtype=self.real_dtype)
        if self.dimensions.shape != (3,) or not np.all(np.isfinite(self.dimensions)) or np.any(self.dimensions <= 0):
            raise ValueError("dimensions must contain three finite positive lengths")
        self.Lx, self.Ly, self.Lz = self.dimensions
        self.box_dim = self.dimensions
        self.V = float(np.prod(self.dimensions))
        if set(compositions) - set(self.species):
            raise ValueError("compositions supports only B, I, and BI")
        self.compositions = {}
        for spec in self.species:
            count = compositions.get(spec, 0)
            if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or count < 0:
                raise ValueError("compositions must contain nonnegative integer counts")
            self.compositions[spec] = int(count)
        self.N_molecule = sum(self.compositions.values())
        if self.N_molecule == 0:
            raise ValueError("at least one molecule is required")
        for value in (frequency_cutoff, frequency_span, dipole_threshold, intensity_threshold):
            if not np.isfinite(value) or value < 0:
                raise ValueError("mode thresholds must be finite and nonnegative")
        if active_frequency is not None and not np.isfinite(active_frequency):
            raise ValueError("active_frequency must be finite")
        if x_coordinate is not None and (not np.isfinite(x_coordinate) or not 0 <= x_coordinate <= self.Lx):
            raise ValueError("x_coordinate must lie inside the simulation box")
        self.x_coordinate = x_coordinate
        paths = dict(GAUSSIAN_OUTPUT_PATHS)
        if gaussian_output_path is not None:
            paths.update(gaussian_output_path)
        self.data, self.active_modes = {}, {}
        for spec in self.species:
            raw = read_gaussian_out(paths[spec])
            self.data[spec] = convert_data(raw)
            active = ((raw['frequency'] > frequency_cutoff)
                      & (raw['dipole_strength'] > dipole_threshold)
                      & (raw['intensity'] > intensity_threshold))
            if active_frequency is not None:
                active &= np.abs(raw['frequency'] - active_frequency) <= frequency_span
            self.active_modes[spec] = active
        self.active_species = [s for s in self.species
                               if self.compositions[s] and np.any(self.active_modes[s])]
        counts = [self.compositions[s] for s in self.species]
        self.molecule_species = np.repeat(np.arange(3), counts)
        self.occupations = np.asarray(self.species)[self.molecule_species]
        self.num_active_modes_per_site = np.array(
            [np.count_nonzero(self.active_modes[s]) for s in self.occupations])
        self.N_active = int(np.count_nonzero(self.num_active_modes_per_site))
        self.oscillator_molecule = np.repeat(np.arange(self.N_molecule), self.num_active_modes_per_site)
        self.oscillator_species = self.molecule_species[self.oscillator_molecule]
        self.frequencies = self.get_all_sites_active_modes_property('frequency')
        self.masses = self.get_all_sites_active_modes_property('reduced_mass')
        self.pinning = self.masses * self.frequencies**2
        self._position_ref = 0.5 * self.dimensions
        self._position_scale = 2 * np.pi / (self.dimensions * (1 + 1e-12))
        self.rng = np.random.default_rng(random_seed)
        self.sample(randomize=randomize)

    def __len__(self):
        return len(self.masses)

    def sample(self, seed=None, randomize=True):
        """Resample molecule centers and rigid rotations using a local RNG."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.sites = np.zeros((self.N_molecule, 3), dtype=self.real_dtype)
        self.rotation_matrices = np.tile(np.eye(3, dtype=self.real_dtype), (self.N_molecule, 1, 1))
        if randomize:
            # sampling randomly the molecules' position
            # along with a rotation matrix 
            self.sites[:] = self.rng.uniform(size=self.sites.shape) * self.dimensions
            for i in range(self.N_molecule):
                q, r = np.linalg.qr(self.rng.normal(size=(3, 3)))
                signs = np.sign(np.diag(r))
                signs[signs == 0] = 1
                q *= signs
                if np.linalg.det(q) < 0:
                    q[:, 0] *= -1
                self.rotation_matrices[i] = q
        if self.x_coordinate is not None:
            self.sites[:, 0] = self.x_coordinate
        self.scaled_molecule_positions = (self.sites - self._position_ref) * self._position_scale
        self._scaled_R = self.scaled_molecule_positions[self.oscillator_molecule]

        # retrieving dipole vectors data, and rotate it with the random rotation matrix as above
        self.dipole_vectors = self.get_all_sites_active_modes_property('dipole_moment')
        self.dipole_moments = np.linalg.norm(self.dipole_vectors, axis=1)
        self.u = np.divide(self.dipole_vectors, self.dipole_moments[:, None],
                           out=np.zeros_like(self.dipole_vectors),
                           where=self.dipole_moments[:, None] != 0)

    def get_property(self, spec, prop, dipole_active=None):
        """Return species data; optional filtering applies to vibrational arrays."""
        data = self.data[spec][prop]
        if dipole_active is not None:
            if not isinstance(dipole_active, (bool, np.bool_)):
                raise ValueError("dipole_active must be True, False, or None")
            if prop not in ('frequency', 'intensity', 'reduced_mass', 'dipole_strength', 'dipole_moment'):
                raise ValueError("only vibrational properties can be filtered")
            mask = self.active_modes[spec]
            data = data[mask if dipole_active else ~mask]
        return data

    def get_all_sites_active_modes_property(self, prop, rotate=True):
        if prop not in ('frequency', 'intensity', 'reduced_mass', 'dipole_strength', 'dipole_moment'):
            raise ValueError("expected a vibrational property")
        values = np.concatenate([self.get_property(s, prop, True) for s in self.occupations])
        if rotate and prop == 'dipole_moment':
            values = np.einsum('nij,ni->nj', self.rotation_matrices[self.oscillator_molecule], values)
        return values.astype(self.real_dtype, copy=False)

    def get_molar(self):
        """Total concentration in mol/L, including dipole-inactive molecules."""
        return self.N_molecule / (self.V * a0**3 * 1000 * Avogadro)

    @property
    def molecule_positions(self):
        return self.sites.copy()

    @property
    def R(self):
        return self.sites[self.oscillator_molecule]

    def atom_positions(self):
        return self.R.copy()

    def scaled_atom_positions(self):
        return self._scaled_R.copy()

    def scaled_to_original_positions(self, scaled_positions=None):
        if scaled_positions is None:
            scaled_positions = self.scaled_molecule_positions
        return np.asarray(scaled_positions, dtype=self.real_dtype) / self._position_scale + self._position_ref

    def get_hessian(self, form, dtype=None, backend="numpy"):
        dtype = self.dtype if dtype is None else dtype
        if form == "matrix":
            return generate_hessian_matrix(self.frequencies, self.masses, dtype=dtype)
        if form == "operator":
            return EnsembleWCO6Hessian(self.frequencies, self.masses, dtype=dtype, backend=backend)
        raise ValueError(f"Unsupported Hessian form: {form}")
