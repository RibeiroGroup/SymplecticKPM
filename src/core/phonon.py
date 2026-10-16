r"""Scalar phonons on an open rectangular lattice in the yz plane.

H = sum_i p_i**2/(2*m_i) + sum_<ij> K_ij*(q_i-q_j)**2/2
    + sum_i pinning_i*q_i**2/2.

Sites are ordered by ``i = iy * Nz + iz`` (z varies fastest), and canonical
coordinates are ordered as ``[q, p]``. Each undirected bond is counted once.
All lengths, masses and spring constants use internal atomic units.
"""

import numpy as np
from scipy.sparse.linalg import LinearOperator

from core.linear_phonon import BasePhonon
from core.precision import resolve_precision

try:
    from cupyx.scipy.sparse.linalg import LinearOperator as CuPyLinearOperator
except ImportError:  # pragma: no cover - cupy is optional
    CuPyLinearOperator = None


def _array(data, shape, name, dtype, positive=False):
    values = np.asarray(data, dtype=dtype)
    if values.ndim == 0:
        values = np.full(shape, values, dtype=dtype)
    elif values.shape == (int(np.prod(shape)),):
        values = values.reshape(shape)
    elif values.shape != shape:
        raise ValueError(f'{name} must be scalar or have shape {shape} (or be flattened)')
    if not np.all(np.isfinite(values)) or np.any(values <= 0 if positive else values < 0):
        qualifier = 'positive' if positive else 'non-negative'
        raise ValueError(f'{name} must contain finite {qualifier} values')
    return values.copy()


class Phonon2D(BasePhonon):
    """Uniform yz grid with one scalar oscillator and unit dipole per site.

    ``Ny`` and ``Nz`` are integers greater than one. ``x_coordinate`` defaults
    to Lx/2. In each plane direction, site j is at
    ``padding/2 + (j+1)*(L-padding)/(N+1)``. Padding is a total reserved
    distance, split equally between the edges; supply a scalar or (y, z) pair.

    ``spring_constants`` accepts a non-negative scalar, a flat array of all
    bonds (y bonds first, then z bonds), a gamma distribution specification
    ``{'alpha': ..., 'theta': ...}``, or a directional dictionary
    ``{'y': ..., 'z': ...}``. Directional values may be scalars, gamma specs,
    or arrays with shapes (Ny-1, Nz) and (Ny, Nz-1), respectively.
    ``masses`` (strictly positive) and ``pinning`` (non-negative) accept scalars,
    flat site arrays, or (Ny, Nz) arrays.

    ``xy_dipole=True`` samples unit dipoles in the xy plane, matching the
    linear chain; False samples the full sphere. Dipoles describe coupling
    orientation, independently of the scalar mechanical coordinate.
    ``dtype`` selects single or double precision. Unpinned connected grids
    have a translation zero mode and do not satisfy HKPM's default PD check.
    """

    def __init__(self, Lx, Ly, Lz, Ny, Nz, spring_constants, pinning, masses,
                 random_seed=None, xy_dipole=True, padding=0,
                 x_coordinate=None, dtype=np.complex128):
        dimensions = np.asarray([Lx, Ly, Lz], dtype=float)
        if not np.all(np.isfinite(dimensions)) or np.any(dimensions <= 0):
            raise ValueError('box dimensions must be finite and positive')
        for name, count in (('Ny', Ny), ('Nz', Nz)):
            if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or count <= 1:
                raise ValueError(f'{name} must be an integer greater than one')
        super().__init__(*dimensions, random_seed)
        self.precision = resolve_precision(dtype)
        self.real_dtype = self.precision.real_dtype
        self.complex_dtype = self.precision.complex_dtype
        self.dtype = self.complex_dtype
        self.dimensions = dimensions.astype(self.real_dtype)
        self.Ny, self.Nz = int(Ny), int(Nz)
        self.N = self.Ny * self.Nz
        self.masses = _array(masses, (Ny, Nz), 'masses', self.real_dtype, positive=True).ravel()
        self.pinning = _array(pinning, (Ny, Nz), 'pinning', self.real_dtype).ravel()
        y_shape, z_shape = (Ny - 1, Nz), (Ny, Nz - 1)
        if isinstance(spring_constants, dict) and ('y' in spring_constants or 'z' in spring_constants):
            if set(spring_constants) != {'y', 'z'}:
                raise ValueError("directional spring_constants must contain exactly 'y' and 'z'")
            self.spring_constants_y = self._springs(spring_constants['y'], y_shape)
            self.spring_constants_z = self._springs(spring_constants['z'], z_shape)
        else:
            n_y = (Ny - 1) * Nz
            bonds = self._springs(spring_constants, (n_y + Ny * (Nz - 1),))
            self.spring_constants_y = bonds[:n_y].reshape(y_shape)
            self.spring_constants_z = bonds[n_y:].reshape(z_shape)
        self.spring_constants = np.concatenate([
            self.spring_constants_y.ravel(), self.spring_constants_z.ravel(),
        ])
        padding = np.asarray(padding, dtype=self.real_dtype)
        if padding.ndim == 0:
            padding = np.repeat(padding, 2)
        if (padding.shape != (2,) or not np.all(np.isfinite(padding))
                or np.any(padding < 0) or np.any(padding >= self.dimensions[1:])):
            raise ValueError('padding must be non-negative and smaller than Ly and Lz')
        self.padding = padding.copy()
        self.x_coordinate = float(Lx / 2 if x_coordinate is None else x_coordinate)
        if not np.isfinite(self.x_coordinate) or not 0 <= self.x_coordinate <= Lx:
            raise ValueError('x_coordinate must lie inside the box')
        self.atoms_spacing = (self.dimensions[1:] - padding) / np.array([Ny + 1, Nz + 1])
        self.Ry = (padding[0] / 2 + np.arange(1, Ny + 1) * self.atoms_spacing[0]).astype(self.real_dtype)
        self.Rz = (padding[1] / 2 + np.arange(1, Nz + 1) * self.atoms_spacing[1]).astype(self.real_dtype)
        y, z = np.meshgrid(self.Ry, self.Rz, indexing='ij')
        self.Ryz = np.column_stack([y.ravel(), z.ravel()])
        self._R = np.column_stack([np.full(self.N, self.x_coordinate, dtype=self.real_dtype), self.Ryz])
        self._position_ref = .5 * self.dimensions
        self._position_scale = 2 * np.pi / (self.dimensions * (1 + 1e-12))
        self.u = self._random_vector_on_unit_sphere(
            self.N, size=2 if xy_dipole else 3, pad_to=3,
        ).astype(self.real_dtype)

    def _springs(self, data, shape):
        if isinstance(data, dict):
            if set(data) != {'alpha', 'theta'}:
                raise ValueError("gamma spring specification requires 'alpha' and 'theta'")
            parameters = np.asarray([data['alpha'], data['theta']], dtype=float)
            if parameters.shape != (2,) or not np.all(np.isfinite(parameters)) or np.any(parameters <= 0):
                raise ValueError('gamma alpha and theta must be finite and positive')
            data = self.rng.gamma(parameters[0], parameters[1], size=shape)
        return _array(data, shape, 'spring_constants', self.real_dtype)

    def atom_positions(self):
        return self._R.copy()

    def scaled_atom_positions(self):
        """Return phases centered at zero, matching molecules.py/field2D.py."""
        return (self._R - self._position_ref) * self._position_scale

    def get_hessian(self, form, dtype=None, backend='numpy'):
        dtype = self.dtype if dtype is None else dtype
        args = dict(spring_constants_y=self.spring_constants_y,
                    spring_constants_z=self.spring_constants_z,
                    masses=self.masses, pinning=self.pinning, dtype=dtype)
        if form == 'matrix':
            return generate_hessian_matrix(**args)
        if form == 'operator':
            return Phonon2DHessian(**args, backend=backend)
        raise ValueError(f'Unsupported Hessian form: {form}')


def generate_hessian_matrix(spring_constants_y, spring_constants_z, masses,
                            pinning, dtype=np.complex64):
    """Build the dense [q, p] Hessian; bond arrays determine grid dimensions."""
    operator = Phonon2DHessianCPU(spring_constants_y, spring_constants_z,
                                 masses, pinning, dtype=dtype)
    # Fill bond contributions explicitly without allocating an identity matrix.
    n = operator.N_half
    result = np.zeros((2 * n, 2 * n), dtype=dtype)
    ids = np.arange(n).reshape(operator.Ny, operator.Nz)
    result[np.arange(n), np.arange(n)] = operator.pinning.ravel()
    for left, right, springs in (
        (ids[:-1].ravel(), ids[1:].ravel(), operator.spring_constants_y.ravel()),
        (ids[:, :-1].ravel(), ids[:, 1:].ravel(), operator.spring_constants_z.ravel()),
    ):
        np.add.at(result, (left, left), springs)
        np.add.at(result, (right, right), springs)
        result[left, right] -= springs
        result[right, left] -= springs
    result[n + np.arange(n), n + np.arange(n)] = 1 / operator.masses.ravel()
    return result


class Phonon2DHessianMixin:
    def _init_data(self, spring_constants_y, spring_constants_z, masses, pinning, dtype):
        # Validate on the host; operator data then reside on the selected backend.
        ky, kz = np.asarray(spring_constants_y), np.asarray(spring_constants_z)
        if ky.ndim != 2 or kz.ndim != 2:
            raise ValueError('directional spring constants must be two-dimensional')
        self.Ny, self.Nz = ky.shape[0] + 1, ky.shape[1]
        if self.Ny <= 1 or self.Nz <= 1 or kz.shape != (self.Ny, self.Nz - 1):
            raise ValueError('incompatible directional spring array shapes')
        real_dtype = resolve_precision(dtype).real_dtype
        self.N_half = self.Ny * self.Nz
        self.spring_constants_y = self.xp.asarray(_array(ky, ky.shape, 'y springs', real_dtype))
        self.spring_constants_z = self.xp.asarray(_array(kz, kz.shape, 'z springs', real_dtype))
        shape = (self.Ny, self.Nz)
        self.masses = self.xp.asarray(_array(masses, shape, 'masses', real_dtype, positive=True))
        self.pinning = self.xp.asarray(_array(pinning, shape, 'pinning', real_dtype))

    def _matmat(self, X):
        xp = self.xp
        X = xp.asarray(X)
        q = X[:self.N_half].reshape(self.Ny, self.Nz, X.shape[1])
        result = xp.zeros(X.shape, dtype=xp.result_type(X.dtype, self.dtype))
        rq = result[:self.N_half].reshape(q.shape)
        rq[:] = self.pinning[..., None] * q
        dy = self.spring_constants_y[..., None] * (q[:-1] - q[1:])
        dz = self.spring_constants_z[..., None] * (q[:, :-1] - q[:, 1:])
        rq[:-1] += dy
        rq[1:] -= dy
        rq[:, :-1] += dz
        rq[:, 1:] -= dz
        result[self.N_half:] = X[self.N_half:] / self.masses.ravel()[:, None]
        return result

    def _matvec(self, x):
        x = self.xp.asarray(x)
        return self._matmat(x.reshape(-1, 1)).reshape(x.shape)

    def _rmatvec(self, x):
        return self._matvec(x)

    def _rmatmat(self, X):
        return self._matmat(X)


class Phonon2DHessianCPU(Phonon2DHessianMixin, LinearOperator):
    def __init__(self, spring_constants_y, spring_constants_z, masses, pinning,
                 dtype=np.complex64):
        self.xp = np
        self._init_data(spring_constants_y, spring_constants_z, masses, pinning, dtype)
        super().__init__(shape=(2 * self.N_half, 2 * self.N_half), dtype=dtype)


class Phonon2DHessianGPU(Phonon2DHessianMixin,
                       CuPyLinearOperator if CuPyLinearOperator is not None else LinearOperator):
    def __init__(self, spring_constants_y, spring_constants_z, masses, pinning,
                 dtype=np.complex64):
        if CuPyLinearOperator is None:
            raise ImportError('cupy/cupyx is required for Phonon2DHessianGPU')
        import cupy as cp
        self.xp = cp
        self._init_data(spring_constants_y, spring_constants_z, masses, pinning, dtype)
        super().__init__(shape=(2 * self.N_half, 2 * self.N_half), dtype=dtype)


def Phonon2DHessian(spring_constants_y, spring_constants_z, masses, pinning,
                    dtype=np.complex64, backend='numpy'):
    if backend not in ('numpy', 'cupy'):
        raise ValueError("backend must be either 'numpy' or 'cupy'")
    cls = Phonon2DHessianCPU if backend == 'numpy' else Phonon2DHessianGPU
    return cls(spring_constants_y, spring_constants_z, masses, pinning, dtype=dtype)
