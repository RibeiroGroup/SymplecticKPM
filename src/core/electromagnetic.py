import os
from dataclasses import dataclass

import numpy as np

from scipy.sparse.linalg import LinearOperator

from core import constant as CONST

try:
    import finufft
except ImportError:
    finufft = None

try:
    import cupy as cp
    from cupyx.scipy.sparse.linalg import LinearOperator as CuPyLinearOperator
except ImportError:  # pragma: no cover - cupy is optional
    cp = None
    CuPyLinearOperator = None

try:
    import cufinufft
except ImportError:  # pragma: no cover - cufinufft is optional
    cufinufft = None

class BaseField:
    def __init__(
            self, 
            Lx, 
            Ly, 
            Lz, 
            kxy,
            kz,
            ignore_V = False,
            sum_method = "fft",
            nufft_eps = 1e-9,
            nufft_nthreads = None,
            backend = "numpy",
            ):
        """
        Base class for electromagnetic field.

        Parameters:
        -----------
        Lx : float
            Dimension of the Cavity/Waveguide along the x direction. This
            is usually the standing direction, where the mirrors are placed.
        Ly : float
            Dimension of the Cavity/WaveGuide along the y direction.
        Lz : float
            Dimension of the Cavity/WaveGuide along the z direction.
        kxy : np.ndarray of shape (N1, 2)
            List of x and y component of the wavevector k
        kz : np.array of shape (N2)
            List of the z component of the wavevector. The wavevectors 
            are assembled as the combination of all kxy and kz. See the
            method `_assemble_kvectors` for the assemble of k-vectors.
        ignore_V : bool
            Whether to ignore volumn in the scaling of the coupling.
            Useful if V has been included in the Rabi splitting.
        sum_method : str, ['nufft', 'fft'], default fft
            Whether to use Non-Uniform Fast Fourier Transform (NUFFT)
            or Fast Fourier Transform (FFT). Note that FFT require 
            uniform grid of atoms position and wavevector kz.
        backend : str, ['numpy', 'cupy]
            Computing backend. Choose 'numpy' for CPU and choose 
            'cupy' for GPU. cuFINUFFT is automatically use for the
            latter option.
        """

        self.sum_method = self._normalize_sum_method(sum_method)
        self.nufft_eps = nufft_eps
        self.nufft_nthreads = self._resolve_nthreads(nufft_nthreads)
        self.backend = self._normalize_backend(backend)
        self.xp = np if self.backend == "numpy" else cp

        self.Lx, self.Ly, self.Lz = Lx, Ly, Lz

        if ignore_V: 
            self.V = 1
        else:
            self.V = Lx * Ly * Lz

        assert isinstance(kxy, np.ndarray) and kxy.ndim == 2 and kxy.shape[1] == 2
        assert isinstance(kz, np.ndarray) and kz.ndim == 1

        self.k_vectors = self._assemble_kvectors(kxy, kz)
        self.kxy = kxy
        self.kz = kz
        
        self.kc = np.sqrt(self.k_vectors[:,0] ** 2 + self.k_vectors[:,1] ** 2)
        self.k = np.sqrt(np.einsum("ki,ki->k", self.k_vectors, self.k_vectors))
        self.omega = self.k * CONST.c
        self.N_photon = 2 * len(self.k)

    @staticmethod
    def _normalize_backend(backend):
        """
        Check backend argument.
        """
        backend = str(backend).lower()
        if backend == "numpy":
            return backend
        if backend == "cupy":
            if cp is None:
                raise ImportError("cupy is required for electromagnetic backend='cupy'")
            return backend
        raise ValueError("backend must be either 'numpy' or 'cupy'")

    def _is_gpu_backend(self):
        """Check whether the backend is cupy (GPU numpy)"""
        return self.backend == "cupy"

    def _as_backend_array(self, values, dtype=None):
        return self.xp.asarray(values, dtype=dtype)

    def _as_backend_contiguous(self, values, dtype=None):
        if self._is_gpu_backend():
            return cp.ascontiguousarray(cp.asarray(values), dtype=dtype)
        return np.ascontiguousarray(values, dtype=dtype)

    @staticmethod
    def _read_nthreads():
        """
        Read number of threads to be used for NUFFT calculations
        """
        value = os.environ.get("OMP_NUM_THREADS")
        if value is None:
            return None
        try:
            nthreads = int(value)
        except ValueError:
            return None
        return nthreads if nthreads > 0 else None

    @classmethod
    def _resolve_nthreads(cls, nthreads):
        if nthreads is None:
            return cls._read_nthreads()
        try:
            nthreads = int(nthreads)
        except (TypeError, ValueError):
            return None
        return nthreads if nthreads > 0 else None

    @staticmethod
    def _normalize_sum_method(method):
        method = "fft" if method is None else str(method).lower()
        if method not in {"fft", "nufft"}:
            raise ValueError("sum method must be either 'fft' or 'nufft'")
        return method

    def _nufft_kwargs(self):
        if self._is_gpu_backend():
            if cufinufft is None:
                raise ImportError("cufinufft is required for backend='cupy' and sum_method='nufft'")
            return {"eps": self.nufft_eps}

        if finufft is None:
            raise ImportError("finufft is required for sum_method='nufft': pip install finufft")
        kwargs = {"eps": self.nufft_eps}
        if self.nufft_nthreads is not None:
            kwargs["nthreads"] = self.nufft_nthreads
        return kwargs
    
    def _scaled_z_for_nufft(self, z):
        """
        Scale the position variable to use with NUFFT.
        """
        if cp is not None and isinstance(z, cp.ndarray):
            z = cp.asnumpy(z)
        z = np.asarray(z, dtype=np.float64)
        if z.ndim != 1:
            raise ValueError("z must be one-dimensional")

        z_ref = 0.5 * self.Lz
        scale = 2.0 * np.pi / (self.Lz * (1.0 + 1e-12))
        scaled_z = scale * (z - z_ref)
        if np.any(scaled_z < -np.pi) or np.any(scaled_z >= np.pi):
            raise ValueError("scaled z coordinates are outside FINUFFT's [-pi, pi) range")
        return scaled_z, z_ref, scale
        
    def _assemble_kvectors(self, kxy, kz):
        """
        Assemble the 3-components k-vectors from the provided list
        of kxy and kz.
        """

        kxy_ = np.repeat(kxy, len(kz), axis = 0)
        kz_ = np.tile(kz, kxy.shape[0])[:,None]

        return np.hstack([kxy_, kz_])

    def _kxR(self, R, index = None):
        """
        Perform the outer product of k-vector and the position
        
        Parameters:
        -----------
        R : np.ndarray of shape (M, 3) or (M)
            Position
        index : None | int, default: None
            The index where to perform outer product between 
            R[:, index] and self.k[:, index]. If None is provided,
            the product is performed on all three axis.
        """

        if index is None:
            return np.einsum('ki,mi->km',self.k_vectors, R)
        else:
            if not isinstance(index, int) or index < 0 or index >= 3:
                raise ValueError("index must be an integer in [0, 2]")
            return np.einsum('k,m->km',self.k_vectors[:,index], R[:,index])

    def _check_R(self, R, shape1 = 3):
        R = np.asarray(R)
        if R.ndim != 2 or R.shape[1] != shape1:
            raise ValueError("R must have shape (n_samples, 3)")
        return R
    
    def _eval_mode_function_TE(self, R):
        raise NotImplementedError

    def _eval_mode_function_TM(self, R):
        raise NotImplementedError

    def eval_mode_function(self, R):
        return self._eval_mode_function_TE(R), self._eval_mode_function_TM(R)

    def get_hessian(self, form, dtype=np.complex64, backend=None):
        """
        Get Pseudo-Hessian in the form of dense matrix or the LinearOperator objects
        
        Parameters:
        -----------
        form : str, ['matrix', 'operator']
            The form of the Hessian matrix, whether the return is a matrix or an operator.
        dtype : data type
            Data type
        backend : str, ['numpy', 'cupy']
            Computing backend. Numpy on CPU and cupy for GPU.
        """
        backend = self.backend if backend is None else self._normalize_backend(backend)
        frequencies = np.tile(self.omega, 2)
        if form == "matrix":
            return generate_hessian_matrix(
                frequencies=frequencies,
                dtype=dtype,
            )
        if form == "operator":
            if backend == "cupy":
                return ElectromagneticFieldHessianGPU(
                    frequencies=frequencies,
                    dtype=dtype,
                )
            return ElectromagneticFieldHessian(
                frequencies=frequencies,
                dtype=dtype,
            )
        raise ValueError(f"Unsupported Hessian form: {form}")

    def _sum_over_atoms_fft(self, values, z):
        """
        Performing sum over atoms using FFT, e.g.
            \sum_m c_m * exp(1j * k * z_m)
        Values is assumed to be 1-dimensional.
        Using the _batch version below for array of coefficients/source.
        Note that the provided kz have to be uniform.

        Parameters:
        -----------
        values : xp.ndarray, xp depend on backend.
            c_m in the above formulas.
        z : xp.ndarray.
            z_m in the above formulas. The spacing between z-points have to be uniform
            e.g., equal to 2 * np.pi * np.fft.fftfreq(len(z), d=dz)

        Returns:
        --------
        fft_sum : xp.ndarray
            Fourier transform result
        """
        values = np.asarray(values)
        z = np.asarray(z)

        if values.ndim != 1 or values.shape[0] != z.shape[0]:
            raise ValueError("values must have shape (n_samples,)")

        if len(z) < 2:
            raise ValueError("At least two z grid points are required for FFT")

        dz = z[1] - z[0]
        if not np.allclose(np.diff(z), dz):
            raise ValueError("R[:, 2] must be a uniform grid for FFT")

        fft_kz = 2 * np.pi * np.fft.fftfreq(len(z), d=dz)
        if len(self.kz) != len(fft_kz) or not np.allclose(self.kz, fft_kz):
            raise ValueError("self.kz must match 2*pi*np.fft.fftfreq(len(R), d=dz)")

        return len(z) * np.fft.ifft(values) * np.exp(1j * self.kz * z[0])

    def _sum_over_atoms_batch_fft(self, values, z):
        xp = self.xp
        values = self._as_backend_array(values)
        if cp is not None and isinstance(z, cp.ndarray):
            z = cp.asnumpy(z)
        z = np.asarray(z)

        if values.ndim != 2 or values.shape[1] != z.shape[0]:
            raise ValueError("values must have shape (n_terms, n_samples)")

        if len(z) < 2:
            raise ValueError("At least two z grid points are required for FFT")

        dz = z[1] - z[0]
        if not np.allclose(np.diff(z), dz):
            raise ValueError("R[:, 2] must be a uniform grid for FFT")

        fft_kz = 2 * np.pi * np.fft.fftfreq(len(z), d=dz)
        if len(self.kz) != len(fft_kz) or not np.allclose(self.kz, fft_kz):
            raise ValueError("self.kz must match 2*pi*np.fft.fftfreq(len(R), d=dz)")

        phase = self._as_backend_array(np.exp(1j * self.kz * z[0])[None, :])
        return len(z) * xp.fft.ifft(values, axis=1) * phase

    def _sum_over_atoms_nufft(self, values, z):
        """
        Performing sum over atoms using NUFFT. This mean that the k-grid and atom positions
        need not to be uniform.

        Parameters:
        -----------
        values : xp.ndarray with xp depend on backend.
            c_m in the above formulas. 1-dimensional array.
        z : xp.ndarray.
            z_m in the above formulas. The spacing between z-points have to be uniform
            e.g., equal to 2 * np.pi * np.fft.fftfreq(len(z), d=dz)

        Returns:
        --------
        fft_sum : xp.ndarray
            Fourier transform result
        """
        values = np.asarray(values)
        z = np.asarray(z, dtype=np.float64)

        if values.ndim != 1 or values.shape[0] != z.shape[0]:
            raise ValueError("values must have shape (n_samples,)")

        values = np.ascontiguousarray(values, dtype=np.complex128)
        source, z_ref, scale = self._scaled_z_for_nufft(z)
        source = np.ascontiguousarray(source, dtype=np.float64)
        target = np.ascontiguousarray(self.kz / scale, dtype=np.float64)
        kwargs = self._nufft_kwargs()

        result = finufft.nufft1d3(
            source,
            values,
            target,
            isign=+1,
            **kwargs,
        )
        return np.exp(1j * self.kz * z_ref) * result

    def _sum_over_atoms_batch_nufft(self, values, z):
        values = self._as_backend_array(values)
        if cp is not None and isinstance(z, cp.ndarray):
            z = cp.asnumpy(z)
        z = np.asarray(z, dtype=np.float64)

        if values.ndim != 2 or values.shape[1] != z.shape[0]:
            raise ValueError("values must have shape (n_terms, n_samples)")

        values = self._as_backend_contiguous(values, dtype=np.complex128)
        source, z_ref, scale = self._scaled_z_for_nufft(z)
        source = self._as_backend_contiguous(source, dtype=np.float64)
        target = self._as_backend_contiguous(self.kz / scale, dtype=np.float64)
        kwargs = self._nufft_kwargs()

        nufft = cufinufft.nufft1d3 if self._is_gpu_backend() else finufft.nufft1d3
        result = nufft(
            source,
            values,
            target,
            isign=+1,
            **kwargs,
        )
        phase = self._as_backend_array(np.exp(1j * self.kz * z_ref)[None, :])
        return phase * result

    def _sum_over_modes_fft(self, coefficients, z):
        coefficients = np.asarray(coefficients)
        z = np.asarray(z)

        if coefficients.ndim != 1 or coefficients.shape[0] != len(self.kz):
            raise ValueError("coefficients must have shape (len(self.kz),)")

        if len(z) < 2:
            raise ValueError("At least two z grid points are required for FFT")

        dz = z[1] - z[0]
        if not np.allclose(np.diff(z), dz):
            raise ValueError("R[:, 2] must be a uniform grid for FFT")

        fft_kz = 2 * np.pi * np.fft.fftfreq(len(z), d=dz)
        if len(self.kz) != len(fft_kz) or not np.allclose(self.kz, fft_kz):
            raise ValueError("self.kz must match 2*pi*np.fft.fftfreq(len(R), d=dz)")

        return len(z) * np.fft.ifft(coefficients * np.exp(1j * self.kz * z[0]))

    def _sum_over_modes_batch_fft(self, coefficients, z):
        xp = self.xp
        coefficients = self._as_backend_array(coefficients)
        if cp is not None and isinstance(z, cp.ndarray):
            z = cp.asnumpy(z)
        z = np.asarray(z)

        if coefficients.ndim != 2 or coefficients.shape[1] != len(self.kz):
            raise ValueError("coefficients must have shape (n_terms, len(self.kz))")

        if len(z) < 2:
            raise ValueError("At least two z grid points are required for FFT")

        dz = z[1] - z[0]
        if not np.allclose(np.diff(z), dz):
            raise ValueError("R[:, 2] must be a uniform grid for FFT")

        fft_kz = 2 * np.pi * np.fft.fftfreq(len(z), d=dz)
        if len(self.kz) != len(fft_kz) or not np.allclose(self.kz, fft_kz):
            raise ValueError("self.kz must match 2*pi*np.fft.fftfreq(len(R), d=dz)")

        phase = self._as_backend_array(np.exp(1j * self.kz * z[0])[None, :])
        return len(z) * xp.fft.ifft(coefficients * phase, axis=1)

    def _sum_over_modes_nufft(self, coefficients, z):
        coefficients = np.asarray(coefficients)
        z = np.asarray(z, dtype=np.float64)

        if coefficients.ndim != 1 or coefficients.shape[0] != len(self.kz):
            raise ValueError("coefficients must have shape (len(self.kz),)")

        target, z_ref, scale = self._scaled_z_for_nufft(z)
        source = np.ascontiguousarray(self.kz / scale, dtype=np.float64)
        coefficients = np.ascontiguousarray(
            coefficients * np.exp(1j * self.kz * z_ref),
            dtype=np.complex128,
        )
        target = np.ascontiguousarray(target, dtype=np.float64)
        kwargs = self._nufft_kwargs()

        return finufft.nufft1d3(
            source,
            coefficients,
            target,
            isign=+1,
            **kwargs,
        )

    def _sum_over_modes_batch_nufft(self, coefficients, z):
        coefficients = self._as_backend_array(coefficients)
        if cp is not None and isinstance(z, cp.ndarray):
            z = cp.asnumpy(z)
        z = np.asarray(z, dtype=np.float64)

        if coefficients.ndim != 2 or coefficients.shape[1] != len(self.kz):
            raise ValueError("coefficients must have shape (n_terms, len(self.kz))")

        target, z_ref, scale = self._scaled_z_for_nufft(z)
        source = self._as_backend_contiguous(self.kz / scale, dtype=np.float64)
        phase = self._as_backend_array(np.exp(1j * self.kz * z_ref)[None, :])
        coefficients = self._as_backend_contiguous(
            coefficients * phase,
            dtype=np.complex128,
        )
        target = self._as_backend_contiguous(target, dtype=np.float64)
        kwargs = self._nufft_kwargs()

        nufft = cufinufft.nufft1d3 if self._is_gpu_backend() else finufft.nufft1d3
        return nufft(
            source,
            coefficients,
            target,
            isign=+1,
            **kwargs,
        )

    def _sum_over_atoms(self, values, z, method=None):
        method = self._normalize_sum_method(self.sum_method if method is None else method)
        if method == "fft":
            return self._sum_over_atoms_fft(values, z)
        return self._sum_over_atoms_nufft(values, z)

    def _sum_over_modes(self, coefficients, z, method=None):
        method = self._normalize_sum_method(self.sum_method if method is None else method)
        if method == "fft":
            return self._sum_over_modes_fft(coefficients, z)
        return self._sum_over_modes_nufft(coefficients, z)

    def _sum_over_atoms_batch(self, values, z, method=None):
        method = self._normalize_sum_method(self.sum_method if method is None else method)
        values = self._as_backend_array(values)
        if method == "fft":
            return self._sum_over_atoms_batch_fft(values, z)
        return self._sum_over_atoms_batch_nufft(values, z)

    def _sum_over_modes_batch(self, coefficients, z, method=None):
        method = self._normalize_sum_method(self.sum_method if method is None else method)
        coefficients = self._as_backend_array(coefficients)
        if method == "fft":
            return self._sum_over_modes_batch_fft(coefficients, z)
        return self._sum_over_modes_batch_nufft(coefficients, z)
    
    def _get_block_scale(self, k0, block):
        if block == 'phi':
            omega_scale = 137 * k0
        elif block == 'pi':
            omega_scale = self.xp.ones_like(k0)
        else:
            raise Exception
        return omega_scale

class WaveGuide(BaseField):
    def __init__(
            self, 
            Lx, 
            Ly, 
            Lz,
            kxy,
            kz,
            ignore_V = True,
            sum_method = "fft",
            nufft_eps = 1e-9,
            nufft_nthreads = None,
            backend = "numpy",
            ):

        super().__init__(
            Lx=Lx, 
            Ly=Ly, 
            Lz=Lz, 
            kxy=kxy,
            kz=kz,
            ignore_V=ignore_V, 
            sum_method=sum_method, 
            nufft_eps=nufft_eps, 
            nufft_nthreads=nufft_nthreads,
            backend=backend,
            )
        
        if np.any(self.kc == 0.0):
            raise ValueError("TM0 mode is not allow in WaveGuide! ")

        self.pre_factor = np.array(
                [1 if np.isclose(k,0) else 2 for k in self.k_vectors[:,0]]
            ) * np.array(
                [1 if np.isclose(k,0) else 2 for k in self.k_vectors[:,1]]
            )

    def _mode_prefactor(self):
        return np.sqrt(self.pre_factor / self.V)

    def _eval_mode_function_TE(self, R):

        R = self._check_R(R)

        n_samples = R.shape[0]

        prefactor = self._mode_prefactor()
        phase = np.exp(1j * self._kxR(R, 2))
        
        fx = -(prefactor * self.k_vectors[:,1] / self.kc)[:, None] * \
            np.cos(self._kxR(R, 0)) * np.sin(self._kxR(R, 1)) * phase
        
        fy = (prefactor * self.k_vectors[:,0] / self.kc)[:, None] * \
            np.sin(self._kxR(R, 0)) * np.cos(self._kxR(R, 1)) * phase
        
        fz = np.zeros((len(self.k_vectors), n_samples), dtype = complex)

        return np.concatenate(
            [fx[:,:,None], fy[:,:,None], fz[:,:,None]],
            axis = 2
            )

    def _eval_mode_function_TM(self, R):

        R = self._check_R(R)

        prefactor = (2 / self.V)
        phase = np.exp(1j * self._kxR(R, 2))

        x = self._kxR(R, 0)
        y = self._kxR(R, 1)

        transverse_scale = (1j * prefactor * self.k_vectors[:, 2] / (self.kc * self.k))[:, None]
        longitudinal_scale = (prefactor * self.kc / self.k)[:, None]

        d_scalar_x = self.k_vectors[:, 0, None] * np.cos(x) * np.sin(y) * phase
        fx = transverse_scale * d_scalar_x

        d_scalar_y = self.k_vectors[:, 1, None] * np.sin(x) * np.cos(y) * phase
        fy = transverse_scale * d_scalar_y

        scalar = np.sin(x) * np.sin(y) * phase
        fz = longitudinal_scale * scalar

        return np.concatenate(
            [fx[:,:,None], fy[:,:,None], fz[:,:,None]],
            axis = 2
            )

    @staticmethod
    def _as_rxy_matrix(Rxy):
        if cp is not None and isinstance(Rxy, cp.ndarray):
            Rxy = cp.asnumpy(Rxy)
        Rxy = np.asarray(Rxy, dtype=np.float64)
        if Rxy.ndim == 1:
            if len(Rxy) != 2:
                raise ValueError("Rxy must have shape (2,) or (n_chains, 2)")
            return Rxy[None, :]
        if Rxy.ndim == 2 and Rxy.shape[1] == 2:
            return Rxy
        raise ValueError("Rxy must have shape (2,) or (n_chains, 2)")

    @staticmethod
    def _as_chain_vector_data(values, n_chains, n_z, component_dim, name):
        if cp is not None and isinstance(values, cp.ndarray):
            values = cp.asarray(values)
        else:
            values = np.asarray(values)
        if values.ndim == 2 and values.shape == (n_z, component_dim) and n_chains == 1:
            return values[None, :, :]
        if values.ndim == 2 and values.shape == (n_chains * n_z, component_dim):
            return values.reshape(n_chains, n_z, component_dim)
        if values.ndim == 3 and values.shape == (n_chains, n_z, component_dim):
            return values
        raise ValueError(
            f"{name} must have shape ({n_z}, {component_dim}) for one chain, "
            f"({n_chains * n_z}, {component_dim}), or "
            f"({n_chains}, {n_z}, {component_dim})"
        )

    def _fft_sum_precompute(self, Rxy, block):
        """
        Precompute the block involving X and Y component, which can be reused 
        multiple times.
        """
        xp = self.xp
        Rxy = self._as_rxy_matrix(Rxy)
        Rxy_backend = self._as_backend_array(Rxy)

        n_blocks = len(self.kxy)
        n_kz = len(self.kz)

        # note that kxy has shape (Nm, Nxy , 1) and kz has shape (Nm, 1, Nz)
        # x and y now have shape (Nm, 1, 1)
        kxy = self._as_backend_array(self.kxy)
        kz = self._as_backend_array(self.kz)[None, None, :]
        kx = kxy[None, :, 0, None]
        ky = kxy[None, :, 1, None]
        kc = xp.sqrt(kx**2 + ky**2)
        k0 = xp.sqrt(kc**2 + kz**2)
        x = kx * Rxy_backend[:, 0][:, None, None]
        y = ky * Rxy_backend[:, 1][:, None, None]

        prefactor_te = self._as_backend_array(self._mode_prefactor().reshape(n_blocks, n_kz))
        prefactor_tm = 2 / self.V
        omega_scale = self._get_block_scale(k0, block)

        # stacking different component of the field profile along 
        # the x and y direction. For example, the first two elements 
        # are x and y components of TE mode (z component are zero).
        # Size of the block: 5 x len(Rxy) x len(kxy) len(kz) 
        # (np.stack generate 1 axis)
        factors = xp.stack(
            [
                -omega_scale * prefactor_te * (ky / kc) * xp.cos(x) * xp.sin(y),
                omega_scale * prefactor_te * (kx / kc) * xp.sin(x) * xp.cos(y),
                1j
                * omega_scale
                * prefactor_tm
                * (kz / k0)
                * (kx / kc)
                * xp.cos(x)
                * xp.sin(y),
                1j
                * omega_scale
                * prefactor_tm
                * (kz / k0)
                * (ky / kc)
                * xp.sin(x)
                * xp.cos(y),
                omega_scale * prefactor_tm * (kc / k0) * xp.sin(x) * xp.sin(y),
            ],
            axis=0,
        )

        return {
            "block": block,
            "Rxy": Rxy.copy(),
            "factors": self._as_backend_contiguous(factors),
        }

    def _check_precomputed_sum_block(self, Rxy, block, precomputed_block):
        Rxy = self._as_rxy_matrix(Rxy)

        if precomputed_block is None:
            precomputed_block = self._fft_sum_precompute(Rxy, block)
        elif precomputed_block.get("block") != block:
            raise ValueError("precomputed_block was generated for a different block")
        elif not np.allclose(precomputed_block.get("Rxy"), Rxy):
            raise ValueError("precomputed_block was generated for a different Rxy")

        factors = precomputed_block["factors"]
        expected_shape = (5, Rxy.shape[0], len(self.kxy), len(self.kz))
        if factors.shape != expected_shape:
            raise ValueError("precomputed_block has incompatible factor shape")
        return precomputed_block

    def _fft_sum(self, Rxy, Rz, U, vector, block, method=None, precomputed_block=None):
        Rz = np.asarray(Rz, dtype=np.float64)
        if Rz.ndim != 1:
            raise ValueError("Rz must be one-dimensional")

        xp = self.xp
        vector = self._as_backend_array(vector)
        if vector.ndim != 2 or vector.shape[0] != 2 * len(self.k):
            raise ValueError("vector must have shape (2 * len(self.k), nvecs)")

        precomputed_block = self._check_precomputed_sum_block(
            Rxy,
            block,
            precomputed_block,
        )

        vec_te = vector[:len(self.k), :]
        vec_tm = vector[len(self.k):, :]
        nvecs = vector.shape[1]
        n_blocks = len(self.kxy)
        n_Rxy = precomputed_block["Rxy"].shape[0]
        n_kz = len(self.kz)
        U = self._as_backend_array(self._as_chain_vector_data(U, n_Rxy, len(Rz), 3, "U"))

        factors = precomputed_block["factors"]

        # stacking vector block corresponding to each 
        # field profile. Has shape of 5 x len(Rxy) x len(kxy) x len(kz) x nvecs
        vec_te_blocks = vec_te.reshape(n_blocks, n_kz, nvecs)[None,:,:,:]
        vec_tm_blocks = vec_tm.reshape(n_blocks, n_kz, nvecs)[None,:,:,:]
        vec_blocks = xp.stack(
            [
                vec_te_blocks,
                vec_te_blocks,
                vec_tm_blocks,
                vec_tm_blocks,
                vec_tm_blocks,
            ],
            axis=0,
        )

        # coeffs INITIALLY has shape 5 x len(Rxy) x len(kxy) x len(kz) x nvecs
        coeffs = factors[:, :, :, :, None] * vec_blocks
        
        #coeffs = coeffs.transpose(0, 1, 3, 2).reshape(5 * n_blocks * nvecs, n_kz)

        # sum over len(kxy) axis (2)
        # then swap axis if nvecs with len(kz)
        # then contract to (5 * len(Rxy) * nvecs) x len(kz)
        coeffs = coeffs.sum(axis = 2)
        coeffs = self._as_backend_contiguous(
            coeffs.transpose(0, 1, 3, 2).reshape(5 * nvecs * n_Rxy, n_kz)
        )

        mode_sums = self._sum_over_modes_batch(
            coeffs,
            Rz,
            method=method,
        )

        #mode_sums = mode_sums.reshape(5, n_blocks, nvecs, len(Rz))
        #component_sums = mode_sums.sum(axis=1)

        component_sums = mode_sums.reshape(5, n_Rxy, nvecs, len(Rz))
        component_sums = component_sums.transpose(0, 1, 3, 2)

        result = (
            U[:, :, 0, None] * component_sums[0]
            + U[:, :, 1, None] * component_sums[1]
            + U[:, :, 0, None] * component_sums[2]
            + U[:, :, 1, None] * component_sums[3]
            + U[:, :, 2, None] * component_sums[4]
        )

        return result.reshape(n_Rxy * len(Rz), nvecs), precomputed_block

    def _nufft_sum(self, Rxy, Rz, U, vector, block, precomputed_block=None):
        return self._fft_sum(
            Rxy,
            Rz,
            U,
            vector,
            block,
            method="nufft",
            precomputed_block=precomputed_block,
        )

    def _fft_sum_transpose(
            self,
            Rxy,
            Rz,
            U,
            vector,
            block,
            method=None,
            precomputed_block=None,
            ):
        """
        Evaluate the atom-to-mode contraction matching Interaction.get_matrices().

        For block='phi', the returned complex vector is frequency-weighted so
        g * imag(result) matches I_q_phi @ vector. For block='pi',
        g * real(result) matches I_q_pi @ vector.
        """
        Rz = np.asarray(Rz, dtype=np.float64)
        if Rz.ndim != 1:
            raise ValueError("Rz must be one-dimensional")

        precomputed_block = self._check_precomputed_sum_block(
            Rxy,
            block,
            precomputed_block,
        )

        n_blocks = len(self.kxy)
        n_kz = len(self.kz)
        n_Rxy = precomputed_block["Rxy"].shape[0]
        U = self._as_backend_array(self._as_chain_vector_data(U, n_Rxy, len(Rz), 3, "U"))
        xp = self.xp
        vector = self._as_backend_array(vector)
        if vector.ndim == 2:
            nvecs = vector.shape[1]
        elif vector.ndim == 3:
            nvecs = vector.shape[2]
        else:
            raise ValueError("vector must be a 2D or 3D array")
        vector = self._as_backend_array(self._as_chain_vector_data(vector, n_Rxy, len(Rz), nvecs, "vector"))

        # shape:  5 x len(Rxy) x len(kxy) x len(kz) 
        factors = precomputed_block["factors"]

        atom_values = xp.stack(
            [
                vector * U[:, :, 0, None],
                vector * U[:, :, 1, None],
                vector * U[:, :, 0, None],
                vector * U[:, :, 1, None],
                vector * U[:, :, 2, None],
            ],
            axis=0,
        )
        atom_values = atom_values.transpose(0, 1, 3, 2)
        atom_values = atom_values.reshape(5 * nvecs * n_Rxy, len(Rz))

        atom_sums = self._sum_over_atoms_batch(
            atom_values,
            Rz,
            method=method,
        ).reshape(5, n_Rxy, nvecs, n_kz)

        factors = factors[:, :, :, :, None]
        atom_sums = atom_sums.transpose(0, 1, 3, 2)[:, :, None, :, :]

        result_components = factors * atom_sums
        result_components = result_components.sum(axis = 1)

        result_te = result_components[:2].sum(axis=0)
        result_tm = result_components[2:].sum(axis=0)
        result = xp.vstack([
            result_te.reshape(len(self.k), nvecs),
            result_tm.reshape(len(self.k), nvecs),
        ])

        return result, precomputed_block

    def _nufft_sum_transpose(self, Rxy, Rz, U, vector, block, precomputed_block=None):
        return self._fft_sum_transpose(
            Rxy,
            Rz,
            U,
            vector,
            block,
            method="nufft",
            precomputed_block=precomputed_block,
        )


class FabryPerotCavity(BaseField):
    """
    Fabry-Perot cavity with mirrors normal to the x axis.

    The standing cavity direction is x, so the base cavity mode is described by
    k_vectors=[kx, 0, 0].  The z component is kept as the fast summation axis so
    the FFT/NUFFT coupling helpers can loop over [kx, ky] and transform along z.
    """
    def __init__(
            self,
            Lx,
            Ly,
            Lz,
            kxy,
            kz,
            ignore_V = False,
            sum_method = "fft",
            nufft_eps = 1e-9,
            nufft_nthreads = None,
            backend = "numpy",
            ):

        super().__init__(
            Lx=Lx,
            Ly=Ly,
            Lz=Lz,
            kxy=kxy,
            kz=kz,
            ignore_V=ignore_V,
            sum_method=sum_method,
            nufft_eps=nufft_eps,
            nufft_nthreads=nufft_nthreads,
            backend=backend,
            )

        self.kappa = np.sqrt(self.k_vectors[:,1] ** 2 + self.k_vectors[:,2] ** 2)
        self._mode_prefactor_values = np.full(len(self.k), np.sqrt(1 / self.V), dtype=float)

    def _mode_prefactor(self):
        return self._mode_prefactor_values

    def _kappa_unit(self):
        kappa_unit = np.zeros_like(self.k_vectors, dtype=float)
        nonzero = ~np.isclose(self.kappa, 0.0)
        kappa_unit[nonzero, 1] = self.k_vectors[nonzero, 1] / self.kappa[nonzero]
        kappa_unit[nonzero, 2] = self.k_vectors[nonzero, 2] / self.kappa[nonzero]
        kappa_unit[~nonzero, 2] = 1.0
        return kappa_unit

    def _eta(self):
        kappa_unit = self._kappa_unit()
        eta = np.zeros_like(kappa_unit)
        eta[:, 1] = kappa_unit[:, 2]
        eta[:, 2] = -kappa_unit[:, 1]
        return eta

    def _eval_mode_function_TE(self, R):

        R = self._check_R(R)

        prefactor = self._mode_prefactor()
        phase = np.exp(1j * (self._kxR(R, 1) + self._kxR(R, 2)))
        standing = np.sin(self._kxR(R, 0))

        eta = self._eta()
        scalar = (prefactor[:, None] * standing * phase)[:, :, None]

        return scalar * eta[:, None, :]

    def _eval_mode_function_TM(self, R):

        R = self._check_R(R)

        prefactor = self._mode_prefactor()
        phase = np.exp(1j * (self._kxR(R, 1) + self._kxR(R, 2)))
        standing_sin = np.sin(self._kxR(R, 0))
        standing_cos = np.cos(self._kxR(R, 0))

        kappa_unit = self._kappa_unit()
        kx = self.k_vectors[:, 0]
        normal = np.zeros_like(self.k_vectors)
        normal[:, 0] = 1.0

        normal_scale = np.divide(
            self.kappa,
            self.k,
            out=np.zeros_like(self.kappa),
            where=~np.isclose(self.k, 0.0),
        )
        parallel_scale = np.divide(
            kx,
            self.k,
            out=np.zeros_like(kx),
            where=~np.isclose(self.k, 0.0),
        )

        normal_term = (
            prefactor[:, None, None]
            * standing_cos[:, :, None]
            * phase[:, :, None]
            * normal_scale[:, None, None]
            * normal[:, None, :]
        )
        parallel_term = (
            -1j
            * prefactor[:, None, None]
            * standing_sin[:, :, None]
            * phase[:, :, None]
            * parallel_scale[:, None, None]
            * kappa_unit[:, None, :]
        )

        return normal_term + parallel_term

    def _fft_sum_precompute(self, Rxy, block):
        xp = self.xp
        Rxy = WaveGuide._as_rxy_matrix(Rxy)
        Rxy_backend = self._as_backend_array(Rxy)

        n_kz = len(self.kz)
        kxy = self._as_backend_array(self.kxy)
        kx = kxy[None, :, 0, None]
        ky = kxy[None, :, 1, None]
        kz = self._as_backend_array(self.kz)[None, None, :]
        kappa = xp.sqrt(ky**2 + kz**2)
        k0 = xp.sqrt(kx**2 + kappa**2)
        kappa_is_zero = xp.isclose(kappa, 0.0)
        kappa_safe = xp.where(kappa_is_zero, 1.0, kappa)
        kappa_unit_y = xp.where(kappa_is_zero, 0.0, ky / kappa_safe)
        kappa_unit_z = xp.where(kappa_is_zero, 1.0, kz / kappa_safe)

        prefactor = self._as_backend_array(self._mode_prefactor().reshape(len(self.kxy), n_kz))
        x = kx * Rxy_backend[:, 0][:, None, None]
        y_phase = xp.exp(1j * ky * Rxy_backend[:, 1][:, None, None])
        mode_base = self._get_block_scale(k0, block) * prefactor * y_phase

        k0_is_zero = xp.isclose(k0, 0.0)
        k0_safe = xp.where(k0_is_zero, 1.0, k0)
        kx_over_k0 = xp.where(k0_is_zero, 0.0, kx / k0_safe)
        kappa_over_k0 = xp.where(k0_is_zero, 0.0, kappa / k0_safe)

        factors = xp.stack(
            [
                mode_base * xp.sin(x) * kappa_unit_z,
                -mode_base * xp.sin(x) * kappa_unit_y,
                mode_base * kappa_over_k0 * xp.cos(x),
                -1j * mode_base * kx_over_k0 * xp.sin(x) * kappa_unit_y,
                -1j * mode_base * kx_over_k0 * xp.sin(x) * kappa_unit_z,
            ],
            axis=0,
        )

        return {
            "block": block,
            "Rxy": Rxy.copy(),
            "factors": self._as_backend_contiguous(factors),
        }

    def _fft_sum(
            self,
            Rxy,
            Rz,
            U,
            vector,
            block,
            method=None,
            precomputed_data=None
            ):
        Rz = np.asarray(Rz, dtype=np.float64)
        if Rz.ndim != 1:
            raise ValueError("Rz must be one-dimensional")

        xp = self.xp
        vector = self._as_backend_array(vector)
        if vector.ndim != 2 or vector.shape[0] != 2 * len(self.k):
            raise ValueError(
                "vector must have shape (2 * len(self.k), nvecs)"
            )

        Rxy = WaveGuide._as_rxy_matrix(Rxy)

        if precomputed_data is None:
            precomputed_data = self._fft_sum_precompute(Rxy, block)
        elif precomputed_data.get("block") != block:
            raise ValueError("precomputed_data was generated for a different block")
        elif not np.allclose(precomputed_data.get("Rxy"), Rxy):
            raise ValueError("precomputed_data was generated for a different Rxy")

        vec_te = vector[:len(self.k), :]
        vec_tm = vector[len(self.k):, :]
        nvecs = vector.shape[1]
        n_blocks = len(self.kxy)
        n_Rxy = Rxy.shape[0]
        n_kz = len(self.kz)
        U = self._as_backend_array(WaveGuide._as_chain_vector_data(U, n_Rxy, len(Rz), 3, "U"))

        factors = precomputed_data["factors"]
        if factors.shape != (5, n_Rxy, n_blocks, n_kz):
            raise ValueError("precomputed_data has incompatible factor shape")

        vec_te_blocks = vec_te.reshape(n_blocks, n_kz, nvecs)[None, :, :, :]
        vec_tm_blocks = vec_tm.reshape(n_blocks, n_kz, nvecs)[None, :, :, :]
        vec_blocks = xp.stack(
            [
                vec_te_blocks,
                vec_te_blocks,
                vec_tm_blocks,
                vec_tm_blocks,
                vec_tm_blocks,
            ],
            axis=0,
        )

        coeffs = factors[:, :, :, :, None] * vec_blocks
    
        coeffs = coeffs.sum(axis = 2)
        coeffs = self._as_backend_contiguous(
            coeffs.transpose(0, 1, 3, 2).reshape(5 * n_Rxy * nvecs, n_kz)
        )

        mode_sums = self._sum_over_modes_batch(
            coeffs,
            Rz,
            method=method,
        ).reshape(5, n_Rxy, nvecs, len(Rz))

        component_sums = mode_sums.transpose(0, 1, 3, 2)

        result = (
            U[:, :, 1, None] * component_sums[0]
            + U[:, :, 2, None] * component_sums[1]
            + U[:, :, 0, None] * component_sums[2]
            + U[:, :, 1, None] * component_sums[3]
            + U[:, :, 2, None] * component_sums[4]
        )

        return result.reshape(n_Rxy * len(Rz), nvecs), precomputed_data

    def _nufft_sum(
            self,
            Rxy,
            Rz,
            U,
            vector,
            block,
            precomputed_data=None,
            ):
        return self._fft_sum(
            Rxy,
            Rz,
            U,
            vector,
            block,
            method="nufft",
            precomputed_data=precomputed_data,
        )

    def _fft_sum_transpose(
            self,
            Rxy,
            Rz,
            U,
            vector,
            block,
            method=None,
            precomputed_data=None,
            ):
        """
        Evaluate the atom-to-mode contraction matching Interaction.get_matrices().
        """
        Rz = np.asarray(Rz, dtype=np.float64)
        if Rz.ndim != 1:
            raise ValueError("Rz must be one-dimensional")

        Rxy = WaveGuide._as_rxy_matrix(Rxy)

        if precomputed_data is None:
            precomputed_data = self._fft_sum_precompute(Rxy, block)
        elif precomputed_data.get("block") != block:
            raise ValueError("precomputed_data was generated for a different block")
        elif not np.allclose(precomputed_data.get("Rxy"), Rxy):
            raise ValueError("precomputed_data was generated for a different Rxy")

        n_blocks = len(self.kxy)
        n_Rxy = Rxy.shape[0]
        n_kz = len(self.kz)
        xp = self.xp
        U = self._as_backend_array(WaveGuide._as_chain_vector_data(U, n_Rxy, len(Rz), 3, "U"))
        vector = self._as_backend_array(vector)
        if vector.ndim == 2:
            nvecs = vector.shape[1]
        elif vector.ndim == 3:
            nvecs = vector.shape[2]
        else:
            raise ValueError("vector must be a 2D or 3D array")
        vector = self._as_backend_array(WaveGuide._as_chain_vector_data(vector, n_Rxy, len(Rz), nvecs, "vector"))

        factors = precomputed_data["factors"]
        if factors.shape != (5, n_Rxy, n_blocks, n_kz):
            raise ValueError("precomputed_data has incompatible factor shape")

        atom_values = xp.stack(
            [
                vector * U[:, :, 0, None],
                vector * U[:, :, 1, None],
                vector * U[:, :, 2, None],
            ],
            axis=0,
        )
        atom_values = self._as_backend_contiguous(
            atom_values.transpose(0, 1, 3, 2).reshape(3 * n_Rxy * nvecs, len(Rz))
        )

        atom_sums = self._sum_over_atoms_batch(
            atom_values,
            Rz,
            method=method,
        ).reshape(3, n_Rxy, nvecs, n_kz)
        sum_u0, sum_u1, sum_u2 = atom_sums

        result_te = (
            factors[0, :, :, :, None] * sum_u1[:, None, :, :].transpose(0, 1, 3, 2)
            + factors[1, :, :, :, None] * sum_u2[:, None, :, :].transpose(0, 1, 3, 2)
        )
        result_tm = (
            factors[2, :, :, :, None] * sum_u0[:, None, :, :].transpose(0, 1, 3, 2)
            + factors[3, :, :, :, None] * sum_u1[:, None, :, :].transpose(0, 1, 3, 2)
            + factors[4, :, :, :, None] * sum_u2[:, None, :, :].transpose(0, 1, 3, 2)
        )
        result_te = result_te.sum(axis=0)
        result_tm = result_tm.sum(axis=0)
        result = xp.vstack([
            result_te.reshape(len(self.k), nvecs),
            result_tm.reshape(len(self.k), nvecs),
        ])
        
        return result, precomputed_data

    def _nufft_sum_transpose(
            self,
            Rxy,
            Rz,
            U,
            vector,
            block,
            precomputed_data=None,
            ):
        return self._fft_sum_transpose(
            Rxy,
            Rz,
            U,
            vector,
            block,
            method="nufft",
            precomputed_data=precomputed_data,
        )


def generate_hessian_matrix(frequencies, dtype=np.complex64):
    frequencies = np.asarray(frequencies)
    diagonal = np.hstack([frequencies**2, np.ones_like(frequencies)])
    return np.diag(diagonal).astype(dtype, copy=False)


class BaseFieldHessian(LinearOperator):
    def __init__(self, dtype, shape):
        super().__init__(dtype=dtype, shape=shape)


class ElectromagneticFieldHessian(BaseFieldHessian):
    def __init__(self, frequencies, dtype=np.complex64):
        self.frequencies = np.asarray(frequencies, dtype=dtype)
        self.N_half = len(self.frequencies)
        self.dtype = dtype

        super().__init__(
            shape=(2 * self.N_half, 2 * self.N_half),
            dtype=dtype,
        )

    def _matvec(self, x):
        x = np.asarray(x)
        input_was_column = x.ndim == 2 and x.shape[1] == 1
        if input_was_column:
            x = x[:, 0]
        elif x.ndim != 1:
            raise ValueError(
                "ElectromagneticFieldHessian._matvec expects a one-dimensional "
                f"vector or a single-column vector, got shape {x.shape}."
            )
        if x.shape[0] != self.shape[1]:
            raise ValueError(
                "ElectromagneticFieldHessian._matvec received a vector with "
                f"incompatible length {x.shape[0]}; expected {self.shape[1]}."
            )

        result = self._matmat(x[:, None])[:, 0]
        if input_was_column:
            return result[:, None]
        return result

    def _matmat(self, X):
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError(
                "ElectromagneticFieldHessian._matmat expects a 2D array, "
                f"got shape {X.shape}."
            )
        if X.shape[0] != self.shape[1]:
            raise ValueError(
                "ElectromagneticFieldHessian._matmat received an array with "
                f"incompatible row count {X.shape[0]}; expected {self.shape[1]}."
            )

        q = X[: self.N_half, :]
        p = X[self.N_half :, :]

        result = np.zeros(X.shape, dtype=np.result_type(X, self.dtype))
        result[: self.N_half, :] = (self.frequencies**2)[:, None] * q
        result[self.N_half :, :] = p
        return result.astype(self.dtype, copy=False)

    def _rmatvec(self, x):
        return self._matvec(x)

    def _rmatmat(self, X):
        return self._matmat(X)


class ElectromagneticFieldHessianGPU(CuPyLinearOperator if CuPyLinearOperator is not None else LinearOperator):
    def __init__(self, frequencies, dtype=np.complex64):
        if cp is None or CuPyLinearOperator is None:
            raise ImportError("cupy/cupyx is required for ElectromagneticFieldHessianGPU")

        self.frequencies = cp.asarray(frequencies, dtype=dtype)
        self.N_half = len(self.frequencies)
        self.dtype = dtype

        super().__init__(
            shape=(2 * self.N_half, 2 * self.N_half),
            dtype=dtype,
        )

    def _matvec(self, x):
        x = cp.asarray(x)
        input_was_column = x.ndim == 2 and x.shape[1] == 1
        if input_was_column:
            x = x[:, 0]
        elif x.ndim != 1:
            raise ValueError(
                "ElectromagneticFieldHessianGPU._matvec expects a one-dimensional "
                f"vector or a single-column vector, got shape {x.shape}."
            )
        if x.shape[0] != self.shape[1]:
            raise ValueError(
                "ElectromagneticFieldHessianGPU._matvec received a vector with "
                f"incompatible length {x.shape[0]}; expected {self.shape[1]}."
            )

        result = self._matmat(x[:, None])[:, 0]
        if input_was_column:
            return result[:, None]
        return result

    def _matmat(self, X):
        X = cp.asarray(X)
        if X.ndim != 2:
            raise ValueError(
                "ElectromagneticFieldHessianGPU._matmat expects a 2D array, "
                f"got shape {X.shape}."
            )
        if X.shape[0] != self.shape[1]:
            raise ValueError(
                "ElectromagneticFieldHessianGPU._matmat received an array with "
                f"incompatible row count {X.shape[0]}; expected {self.shape[1]}."
            )

        q = X[: self.N_half, :]
        p = X[self.N_half :, :]

        result = cp.zeros(X.shape, dtype=cp.result_type(X, self.dtype))
        result[: self.N_half, :] = (self.frequencies**2)[:, None] * q
        result[self.N_half :, :] = p
        return result.astype(self.dtype, copy=False)

    def _rmatvec(self, x):
        return self._matvec(x)

    def _rmatmat(self, X):
        return self._matmat(X)
