import os

import numpy as np

try:
    import finufft
except ImportError:
    finufft = None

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
            nufft_nthreads = None
            ):
        """
        Base class for 
        """

        self.sum_method = self._normalize_sum_method(sum_method)
        self.nufft_eps = nufft_eps
        self.nufft_nthreads = self._resolve_nthreads(nufft_nthreads)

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

    @staticmethod
    def _read_nthreads():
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
        if finufft is None:
            raise ImportError("finufft is required for sum_method='nufft': pip install finufft")
        kwargs = {"eps": self.nufft_eps}
        if self.nufft_nthreads is not None:
            kwargs["nthreads"] = self.nufft_nthreads
        return kwargs
    
    def _scaled_z_for_nufft(self, z):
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

        kxy_ = np.repeat(kxy, len(kz), axis = 0)
        kz_ = np.tile(kz, kxy.shape[0])[:,None]

        return np.hstack([kxy_, kz_])

    def _kxR(self, R, index = None):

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

    def _sum_over_atoms_fft(self, values, z):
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
        values = np.asarray(values)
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

        return len(z) * np.fft.ifft(values, axis=1) * np.exp(1j * self.kz * z[0])[None, :]

    def _sum_over_atoms_nufft(self, values, z):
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
        values = np.asarray(values)
        z = np.asarray(z, dtype=np.float64)

        if values.ndim != 2 or values.shape[1] != z.shape[0]:
            raise ValueError("values must have shape (n_terms, n_samples)")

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
        return np.exp(1j * self.kz * z_ref)[None, :] * result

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
        coefficients = np.asarray(coefficients)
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

        phase = np.exp(1j * self.kz * z[0])[None, :]
        return len(z) * np.fft.ifft(coefficients * phase, axis=1)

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
        coefficients = np.asarray(coefficients)
        z = np.asarray(z, dtype=np.float64)

        if coefficients.ndim != 2 or coefficients.shape[1] != len(self.kz):
            raise ValueError("coefficients must have shape (n_terms, len(self.kz))")

        target, z_ref, scale = self._scaled_z_for_nufft(z)
        source = np.ascontiguousarray(self.kz / scale, dtype=np.float64)
        coefficients = np.ascontiguousarray(
            coefficients * np.exp(1j * self.kz * z_ref)[None, :],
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
        values = np.asarray(values)
        if method == "fft":
            return self._sum_over_atoms_batch_fft(values, z)
        return self._sum_over_atoms_batch_nufft(values, z)

    def _sum_over_modes_batch(self, coefficients, z, method=None):
        method = self._normalize_sum_method(self.sum_method if method is None else method)
        coefficients = np.asarray(coefficients)
        if method == "fft":
            return self._sum_over_modes_batch_fft(coefficients, z)
        return self._sum_over_modes_batch_nufft(coefficients, z)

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
            nufft_nthreads = None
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
            nufft_nthreads=nufft_nthreads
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

    def _fft_sum(self, Rxy, Rz, U, vector, block, method=None):
        
        assert isinstance(Rxy, np.ndarray) and Rxy.ndim == 1 and len(Rxy) == 2
        assert isinstance(Rz, np.ndarray) and Rz.ndim == 1
        n_samples = len(Rz)

        assert isinstance(U, np.ndarray) and U.ndim == 2 and U.shape[1] == 3
        assert U.shape[0] == n_samples

        assert isinstance(vector, np.ndarray) and vector.ndim == 1 and len(vector) == len(self.k) * 2
        vec1 = vector[:len(self.k)]
        vec2 = vector[len(self.k):]

        result = np.zeros(n_samples, dtype=complex)
        n_kz = len(self.kz)

        for i, kxy in enumerate(self.kxy):
            start = i * n_kz
            end = start + n_kz
            vec1_kz = vec1[start:end]
            vec2_kz = vec2[start:end]

            foo = np.prod(np.where(kxy == 0, 1, 2))
            prefactor_te = np.sqrt(foo / self.V)
            prefactor_tm = 2 / self.V

            kx = kxy[0]; ky = kxy[1]; kc = np.sqrt(kx**2 + ky**2)
            k0 = np.sqrt(kc**2 + self.kz**2)
            kxy_r = kxy * Rxy

            if block == 'phi':
                omega_scale = 137 * k0
            elif block == 'pi':
                omega_scale = np.ones_like(k0)
            else:
                raise Exception

            te_xy = prefactor_te * (
                - U[:,0] * (ky/kc) * np.cos(kxy_r[0]) * np.sin(kxy_r[1])
                + U[:,1] * (kx/kc) * np.sin(kxy_r[0]) * np.cos(kxy_r[1])
            )
            
            tm_xy_base = prefactor_tm * (
                U[:,0] * (kx/kc) * np.cos(kxy_r[0]) * np.sin(kxy_r[1])
                + U[:,1] * (ky/kc) * np.sin(kxy_r[0]) * np.cos(kxy_r[1])
            )

            coefficients = [
                omega_scale * vec1_kz,
                1j * omega_scale * (self.kz/k0) * vec2_kz,
            ]
            multipliers = [te_xy, tm_xy_base]
            if not (np.isclose(kx, 0) or np.isclose(ky, 0)):
                tm_z_base = prefactor_tm * (
                    U[:,2] * np.sin(kxy_r[0]) * np.sin(kxy_r[1])
                )
                coefficients.append(omega_scale * (kc/k0) * vec2_kz)
                multipliers.append(tm_z_base)

            mode_sums = self._sum_over_modes_batch(
                np.vstack(coefficients),
                Rz,
                method=method,
            )
            for multiplier, mode_sum in zip(multipliers, mode_sums):
                result += multiplier * mode_sum

        return result

    def _nufft_sum(self, Rxy, Rz, U, vector, block):
        return self._fft_sum(Rxy, Rz, U, vector, block, method="nufft")

    def _fft_sum_transpose(self, Rxy, Rz, U, vector, block, method=None):
        """
        Evaluate the atom-to-mode contraction matching Interaction.get_matrices().

        For block='phi', the returned complex vector is frequency-weighted so
        g * imag(result) matches I_q_phi @ vector. For block='pi',
        g * real(result) matches I_q_pi @ vector.
        """
        assert isinstance(Rxy, np.ndarray) and Rxy.ndim == 1 and len(Rxy) == 2
        assert isinstance(Rz, np.ndarray) and Rz.ndim == 1
        n_samples = len(Rz)

        assert isinstance(U, np.ndarray) and U.ndim == 2 and U.shape[1] == 3
        assert U.shape[0] == n_samples

        assert isinstance(vector, np.ndarray) and vector.ndim == 1 and len(vector) == n_samples

        if block == 'phi':
            omega_scale = 137 * self.k
        elif block == 'pi':
            omega_scale = np.ones_like(self.k)
        else:
            raise Exception

        result_te = np.zeros(len(self.k), dtype=complex)
        result_tm = np.zeros(len(self.k), dtype=complex)
        n_kz = len(self.kz)

        for i, kxy in enumerate(self.kxy):
            start = i * n_kz
            end = start + n_kz

            foo = np.prod(np.where(kxy == 0, 1, 2))
            prefactor_te = np.sqrt(foo / self.V)
            prefactor_tm = 2 / self.V

            kx = kxy[0]; ky = kxy[1]; kc = np.sqrt(kx**2 + ky**2)
            k0 = np.sqrt(kc**2 + self.kz**2)
            kxy_r = kxy * Rxy

            te_xy = prefactor_te * (
                - U[:,0] * (ky/kc) * np.cos(kxy_r[0]) * np.sin(kxy_r[1])
                + U[:,1] * (kx/kc) * np.sin(kxy_r[0]) * np.cos(kxy_r[1])
            )

            tm_xy_base = prefactor_tm * (
                U[:,0] * (kx/kc) * np.cos(kxy_r[0]) * np.sin(kxy_r[1])
                + U[:,1] * (ky/kc) * np.sin(kxy_r[0]) * np.cos(kxy_r[1])
            )

            atom_values = [
                vector * te_xy,
                vector * tm_xy_base,
            ]
            if not (np.isclose(kx, 0) or np.isclose(ky, 0)):
                tm_z_base = prefactor_tm * (
                    U[:,2] * np.sin(kxy_r[0]) * np.sin(kxy_r[1])
                )
                atom_values.append(vector * tm_z_base)

            atom_sums = self._sum_over_atoms_batch(
                np.vstack(atom_values),
                Rz,
                method=method,
            )
            result_te[start:end] = omega_scale[start:end] * atom_sums[0]
            result_tm[start:end] = (
                omega_scale[start:end]
                * (1j * self.kz / k0)
                * atom_sums[1]
            )

            if len(atom_sums) == 3:
                result_tm[start:end] += (
                    omega_scale[start:end]
                    * (kc / k0)
                    * atom_sums[2]
                )

        return np.hstack([result_te, result_tm])

    def _nufft_sum_transpose(self, Rxy, Rz, U, vector, block):
        return self._fft_sum_transpose(Rxy, Rz, U, vector, block, method="nufft")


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
            nufft_nthreads = None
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
            nufft_nthreads=nufft_nthreads
            )

        self.kappa = np.sqrt(self.k_vectors[:,1] ** 2 + self.k_vectors[:,2] ** 2)
        self._mode_prefactor_values = np.full(len(self.k), np.sqrt(1 / self.V), dtype=float)
        self._kxy_block_data = []
        for kxy in self.kxy:
            kx = kxy[0]
            ky = kxy[1]
            kappa = np.sqrt(ky**2 + self.kz**2)
            k0 = np.sqrt(kx**2 + kappa**2)
            kappa_is_zero = np.isclose(kappa, 0.0)
            kappa_safe = np.where(kappa_is_zero, 1.0, kappa)
            kappa_unit_y = np.where(kappa_is_zero, 0.0, ky / kappa_safe)
            kappa_unit_z = np.where(kappa_is_zero, 1.0, self.kz / kappa_safe)
            self._kxy_block_data.append(
                {
                    "kx": kx,
                    "ky": ky,
                    "kappa": kappa,
                    "k0": k0,
                    "kappa_unit_y": kappa_unit_y,
                    "kappa_unit_z": kappa_unit_z,
                    "eta_y": kappa_unit_z,
                    "eta_z": -kappa_unit_y,
                }
            )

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

    def _fft_sum(self, Rxy, Rz, U, vector, block, method=None):

        assert isinstance(Rxy, np.ndarray) and Rxy.ndim == 1 and len(Rxy) == 2
        assert isinstance(Rz, np.ndarray) and Rz.ndim == 1
        n_samples = len(Rz)

        assert isinstance(U, np.ndarray) and U.ndim == 2 and U.shape[1] == 3
        assert U.shape[0] == n_samples

        assert isinstance(vector, np.ndarray) and vector.ndim == 1 and len(vector) == len(self.k) * 2
        vec1 = vector[:len(self.k)]
        vec2 = vector[len(self.k):]

        result = np.zeros(n_samples, dtype=complex)
        n_kz = len(self.kz)
        prefactor = self._mode_prefactor()

        for i, block_data in enumerate(self._kxy_block_data):
            start = i * n_kz
            end = start + n_kz
            vec1_kz = vec1[start:end]
            vec2_kz = vec2[start:end]

            kx = block_data["kx"]
            ky = block_data["ky"]
            kappa = block_data["kappa"]
            k0 = block_data["k0"]
            x = kx * Rxy[0]
            y_phase = np.exp(1j * ky * Rxy[1])

            if block == 'phi':
                omega_scale = 137 * k0
            elif block == 'pi':
                omega_scale = np.ones_like(k0)
            else:
                raise Exception

            kappa_unit_y = block_data["kappa_unit_y"]
            kappa_unit_z = block_data["kappa_unit_z"]
            eta_y = block_data["eta_y"]
            eta_z = block_data["eta_z"]
            mode_base = prefactor[start:end] * y_phase

            mode_sums = self._sum_over_modes_batch(
                np.vstack([
                    omega_scale * vec2_kz * mode_base * (kappa / k0) * np.cos(x),
                    omega_scale * mode_base * (
                        vec1_kz * np.sin(x) * eta_y
                        - 1j * vec2_kz * (kx / k0) * np.sin(x) * kappa_unit_y
                    ),
                    omega_scale * mode_base * (
                        vec1_kz * np.sin(x) * eta_z
                        - 1j * vec2_kz * (kx / k0) * np.sin(x) * kappa_unit_z
                    ),
                ]),
                Rz,
                method=method,
            )

            result += U[:,0] * mode_sums[0]
            result += U[:,1] * mode_sums[1]
            result += U[:,2] * mode_sums[2]

        return result

    def _nufft_sum(self, Rxy, Rz, U, vector, block):
        return self._fft_sum(Rxy, Rz, U, vector, block, method="nufft")

    def _fft_sum_transpose(self, Rxy, Rz, U, vector, block, method=None):
        """
        Evaluate the atom-to-mode contraction matching Interaction.get_matrices().
        """
        assert isinstance(Rxy, np.ndarray) and Rxy.ndim == 1 and len(Rxy) == 2
        assert isinstance(Rz, np.ndarray) and Rz.ndim == 1
        n_samples = len(Rz)

        assert isinstance(U, np.ndarray) and U.ndim == 2 and U.shape[1] == 3
        assert U.shape[0] == n_samples

        assert isinstance(vector, np.ndarray) and vector.ndim == 1 and len(vector) == n_samples

        if block == 'phi':
            omega_scale = 137 * self.k
        elif block == 'pi':
            omega_scale = np.ones_like(self.k)
        else:
            raise Exception

        result_te = np.zeros(len(self.k), dtype=complex)
        result_tm = np.zeros(len(self.k), dtype=complex)
        n_kz = len(self.kz)
        prefactor = self._mode_prefactor()

        for i, block_data in enumerate(self._kxy_block_data):
            start = i * n_kz
            end = start + n_kz

            kx = block_data["kx"]
            ky = block_data["ky"]
            kappa = block_data["kappa"]
            k0 = block_data["k0"]
            x = kx * Rxy[0]
            y_phase = np.exp(1j * ky * Rxy[1])

            kappa_unit_y = block_data["kappa_unit_y"]
            kappa_unit_z = block_data["kappa_unit_z"]
            eta_y = block_data["eta_y"]
            eta_z = block_data["eta_z"]
            mode_base = prefactor[start:end] * y_phase
            atom_sums = self._sum_over_atoms_batch(
                np.vstack([
                    vector * U[:,0],
                    vector * U[:,1],
                    vector * U[:,2],
                ]),
                Rz,
                method=method,
            )
            sum_u0, sum_u1, sum_u2 = atom_sums

            result_te[start:end] = (
                omega_scale[start:end]
                * mode_base
                * np.sin(x)
                * (
                    eta_y * sum_u1
                    + eta_z * sum_u2
                )
            )

            result_tm[start:end] = (
                omega_scale[start:end]
                * mode_base
                * (
                    (kappa / k0)
                    * np.cos(x)
                    * sum_u0
                    - 1j
                    * (kx / k0)
                    * np.sin(x)
                    * (
                        kappa_unit_y
                        * sum_u1
                        + kappa_unit_z * sum_u2
                    )
                )
            )

        return np.hstack([result_te, result_tm])

    def _nufft_sum_transpose(self, Rxy, Rz, U, vector, block):
        return self._fft_sum_transpose(Rxy, Rz, U, vector, block, method="nufft")
