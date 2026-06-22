import os
import pickle
import sys
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from core.projector import IndicesProjector


RUN_IPR = None

"""

Run test to compare the LanczosHKPM.compute_ipr with simply use multiple individual atoms projector
with compute_moment method and the construct_approximator_function.
"""

# Test configuration is controlled by environment variables:
# RUN_FULL_IPR_TESTS enables the slow integration test when set to 1/true/yes.
# TEST_IPR_OPTIC_TYPE defaults to waveguide.
# TEST_IPR_METHOD defaults to lanczos-fft.
# TEST_IPR_BACKEND defaults to numpy.
# TEST_IPR_N defaults to 1000.
# TEST_IPR_N_BUNDLE defaults to 1.
# TEST_IPR_SEED defaults to 1.
# TEST_IPR_PHONON_FREQ defaults to 500.
# TEST_IPR_COUPLING_STRENGTH_CM defaults to 200.
# TEST_IPR_MAX_FIELD_FREQ defaults to 5000.
# TEST_IPR_MASSES defaults to 1.
# TEST_IPR_PADDING defaults to 100.
# TEST_IPR_KPM_MOMENTS defaults to 3000.
# TEST_IPR_NVECS defaults to 16.
# TEST_IPR_GRID_SIZE defaults to 5000.
# TEST_IPR_REFERENCE_ATOMS defaults to all phonon atoms.
# TEST_IPR_BATCH_SIZE defaults to 100.
# TEST_IPR_OUTPUT defaults to tests/pickle_jar/<optic>-<method>-ipr-test.pkl.

def _enabled():
    return os.environ.get("RUN_FULL_IPR_TESTS", "").lower() in {"1", "true", "yes"}


def _env_int(name, default):
    value = os.environ.get(name)
    return default if value is None else int(value)


def _env_float(name, default):
    value = os.environ.get(name)
    return default if value is None else float(value)


def _progress(message):
    print(f"[test_ipr] {message}", flush=True)


def _as_numpy(values):
    try:
        import cupy as cp
    except ImportError:
        cp = None

    if cp is not None and isinstance(values, cp.ndarray):
        return cp.asnumpy(values)
    return np.asarray(values)


def _as_real_numpy(values):
    values = np.real_if_close(_as_numpy(values))
    if np.iscomplexobj(values):
        np.testing.assert_allclose(values.imag, 0.0, atol=1e-8)
        values = values.real
    return np.asarray(values, dtype=np.float64)


def _assert_reference_close(name, actual, expected):
    np.testing.assert_allclose(
        _as_numpy(actual),
        expected,
        rtol=_env_float("TEST_IPR_REFERENCE_RTOL", 1e-4),
        atol=_env_float("TEST_IPR_REFERENCE_ATOL", 5e-2),
        err_msg=name,
    )


def _test_output_path(args):
    output = os.environ.get("TEST_IPR_OUTPUT")
    default_name = f"{args.optic_type}-{args.method}-ipr-test.pkl"
    if output is None or output == "":
        return Path(__file__).resolve().parent / "pickle_jar" / default_name

    output_path = Path(output)
    if output_path.is_dir():
        return output_path / default_name
    if output_path.suffix == "":
        output_path.mkdir(parents=True, exist_ok=True)
        return output_path / default_name
    return output_path


def _pickle_safe(value):
    try:
        import cupy as cp
    except ImportError:
        cp = None

    if cp is not None and isinstance(value, cp.ndarray):
        return cp.asnumpy(value)
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _pickle_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_pickle_safe(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_pickle_safe(item) for item in value)
    return value


def _args_metadata(args):
    return {
        key: _pickle_safe(value)
        for key, value in vars(args).items()
    }


def _write_plot_pickle(args, phonon_type, payload):
    output_path = _test_output_path(args)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        with output_path.open("rb") as handle:
            existing = pickle.load(handle)
    else:
        existing = {
            "metadata": {
                "description": "Full IPR test output for plotting batched compute_ipr against one-site reference reconstruction.",
                "args": _args_metadata(args),
            },
            "results": {},
        }

    existing["metadata"]["args"] = _args_metadata(args)
    existing["results"][phonon_type] = _pickle_safe(payload)

    with output_path.open("wb") as handle:
        pickle.dump(existing, handle)

    _progress(f"{phonon_type}: wrote plotting data to {output_path}")
    return output_path


def _run_ipr():
    global RUN_IPR
    if RUN_IPR is None:
        import run.run_ipr as run_ipr

        RUN_IPR = run_ipr
    return RUN_IPR


def _args(phonon_type):
    dyson_parameters = (1.0, 500.0) if phonon_type == "dyson" else None
    return Namespace(
        output="",
        force=True,
        optic_type=os.environ.get("TEST_IPR_OPTIC_TYPE", "waveguide"),
        method=os.environ.get("TEST_IPR_METHOD", "lanczos-fft"),
        backend=os.environ.get("TEST_IPR_BACKEND", "numpy"),
        N=_env_int("TEST_IPR_N", 1000),
        N_bundle=_env_int("TEST_IPR_N_BUNDLE", 1),
        seed=_env_int("TEST_IPR_SEED", 1),
        phonon_type=phonon_type,
        phonon_freq=float(os.environ.get("TEST_IPR_PHONON_FREQ", "500")),
        coupling_strength_cm=float(os.environ.get("TEST_IPR_COUPLING_STRENGTH_CM", "200")),
        field_freq=None,
        max_field_freq=float(os.environ.get("TEST_IPR_MAX_FIELD_FREQ", "5000")),
        dyson_parameters=dyson_parameters,
        masses=float(os.environ.get("TEST_IPR_MASSES", "1")),
        padding=float(os.environ.get("TEST_IPR_PADDING", "100")),
        kpm_moments=_env_int("TEST_IPR_KPM_MOMENTS", 3000),
        nvecs=_env_int("TEST_IPR_NVECS", 16),
        grid_size=_env_int("TEST_IPR_GRID_SIZE", 5000),
        max_moment=None,
        ipr_threshold=1e-1,
        symplectic_threshold=1e-2,
    )


def _build_system(args):
    run_ipr = _run_ipr()
    phonon, field, field_gpu, g = run_ipr._construct_system(args)
    H_operator = run_ipr.RUN._construct_hessian_operator(
        args,
        phonon=phonon,
        field=field,
        g=g,
        field_gpu=field_gpu,
    )
    J = run_ipr.RUN.symplecticJ(
        N=H_operator.shape[0],
        dtype=np.complex128,
        backend=args.backend,
    )
    return run_ipr, H_operator, J


def _build_hkpm(args, run_ipr, H_operator, J, projector, projector_names):

    hkpm_params = {
        "lanczos_deg": 80,
        "lanczos_tol": 1e-8,
        "power_iteration_param": {"max_iter": 200, "tol": 1e-5},
    }
    lanczos_hkpm = run_ipr.RUN.LanczosHKPM(
        hessian=H_operator,
        symplecticJ=J,
        projector=projector,
        projector_names=projector_names,
        backend=args.backend,
        skip_pd_check=True,
        **hkpm_params,
    )
    return lanczos_hkpm


def _compute_ipr(lanczos_hkpm, args, projector, batch_size):
    return lanczos_hkpm.compute_ipr(
        M=_run_ipr()._ipr_moment_count(args),
        nvecs=args.nvecs,
        projector=projector,
        seed=args.seed,
        batch_size=batch_size,
        grid_size=args.grid_size,
    )


class TestIPR(unittest.TestCase):
    @unittest.skipUnless(_enabled(), "set RUN_FULL_IPR_TESTS=1 to run")
    def test_compute_ipr_matches_sum_of_single_atom_projectors(self):
        for phonon_type in ("ordered", "dyson"):
            with self.subTest(phonon_type=phonon_type):
                self._check_phonon_type(phonon_type)

    def _check_phonon_type(self, phonon_type):
        args = _args(phonon_type)

        _progress(f"{phonon_type}: constructing system")
        run_ipr, H_operator, J = _build_system(args)

        phonon_indices = _as_numpy(H_operator.phonon_half_indices)
        reference_count = _env_int("TEST_IPR_REFERENCE_ATOMS", len(phonon_indices))
        if reference_count <= 0:
            raise ValueError("TEST_IPR_REFERENCE_ATOMS must be positive")
        phonon_indices = phonon_indices[:reference_count]
        _progress(
            f"{phonon_type}: testing {len(phonon_indices)} phonon indices, "
            f"M={run_ipr._ipr_moment_count(args)}, nvecs={args.nvecs}, grid={args.grid_size}"
        )

        batched_projector = IndicesProjector(
            dim=H_operator.shape[0],
            indices=phonon_indices,
            backend=args.backend,
        )
        batched_hkpm = _build_hkpm(
            args,
            run_ipr,
            H_operator,
            J,
            projector=batched_projector,
            projector_names="phonon",
        )
        _progress(
            f"{phonon_type}: running batched compute_ipr with batch_size="
            f"{_env_int('TEST_IPR_BATCH_SIZE', 100)}"
        )
        batched = _compute_ipr(
            batched_hkpm,
            args,
            batched_projector,
            batch_size=_env_int("TEST_IPR_BATCH_SIZE", 100),
        )

        rho_sum = np.zeros_like(_as_numpy(batched["rho_sum"]), dtype=np.float64)
        rho2_sum = np.zeros_like(_as_numpy(batched["rho2_sum"]), dtype=np.float64)
        reference_site_rho = []

        reference_projectors = [
            IndicesProjector(
                dim=H_operator.shape[0],
                indices=np.array([int(index)]),
                backend=args.backend,
            )
            for index in phonon_indices
        ]
        reference_names = [f"phonon {i}" for i in range(len(reference_projectors))]
        reference_hkpm = _build_hkpm(
            args,
            run_ipr,
            H_operator,
            J,
            projector=reference_projectors,
            projector_names=reference_names,
        )
        reference_hkpm.Hw_scalar = batched_hkpm.Hw_scalar

        _progress(
            f"{phonon_type}: running reference compute_moment with "
            f"{len(reference_projectors)} one-atom projectors"
        )
        reference_result = reference_hkpm.compute_moment(
            M=run_ipr._ipr_moment_count(args),
            nvecs=args.nvecs,
            seed=args.seed,
        )

        _progress(f"{phonon_type}: reconstructing reference DOS columns")
        for projector_index, projector_name in enumerate(reference_names):
            if projector_index % 100 == 0:
                _progress(
                    f"{phonon_type}: reconstructed "
                    f"{projector_index}/{len(reference_names)} projectors"
                )
            dos = run_ipr.construct_approximator(
                reference_result,
                projector_selection=projector_name,
                max_moment=args.max_moment,
                grid_size=args.grid_size,
            )
            rho = _as_real_numpy(dos["rho_ph"])
            reference_site_rho.append(rho)
            rho_sum += rho
            rho2_sum += rho * rho

        expected_ipr = np.divide(
            rho2_sum,
            rho_sum * rho_sum,
            out=np.zeros_like(rho_sum, dtype=np.float64),
            where=rho_sum != 0.0,
        )

        rho_floor = _env_float("TEST_IPR_DOS_FLOOR", args.ipr_threshold)
        stable = np.abs(rho_sum) > rho_floor
        reference_site_rho = np.asarray(reference_site_rho, dtype=np.float64)
        _write_plot_pickle(
            args,
            phonon_type,
            {
                "batched": {
                    "E": _as_real_numpy(batched["E"]),
                    "rho_sum": _as_real_numpy(batched["rho_sum"]),
                    "rho2_sum": _as_real_numpy(batched["rho2_sum"]),
                    "ipr": _as_real_numpy(batched["ipr"]),
                    "runtime": batched.get("runtime", {}),
                    "metadata": batched.get("metadata", {}),
                },
                "reference": {
                    "E": _as_real_numpy(dos["E"]),
                    "rho_sum": rho_sum,
                    "rho2_sum": rho2_sum,
                    "ipr": expected_ipr,
                    "site_rho": reference_site_rho,
                    "projector_names": reference_names,
                    "runtime": reference_result.runtime,
                    "Hw_scalar": reference_result.Hw_scalar,
                },
                "comparison": {
                    "stable_mask": stable,
                    "rho_floor": rho_floor,
                    "rho_sum_delta": _as_real_numpy(batched["rho_sum"]) - rho_sum,
                    "rho2_sum_delta": _as_real_numpy(batched["rho2_sum"]) - rho2_sum,
                    "ipr_delta": _as_real_numpy(batched["ipr"]) - expected_ipr,
                    "reference_rtol": _env_float("TEST_IPR_REFERENCE_RTOL", 1e-4),
                    "reference_atol": _env_float("TEST_IPR_REFERENCE_ATOL", 5e-2),
                },
                "metadata": {
                    "phonon_type": phonon_type,
                    "phonon_indices": phonon_indices,
                    "reference_count": reference_count,
                    "batch_size": _env_int("TEST_IPR_BATCH_SIZE", 100),
                    "effective_moments": run_ipr._ipr_moment_count(args),
                },
            },
        )

        _progress(f"{phonon_type}: comparing batched IPR with reference")
        np.testing.assert_allclose(_as_real_numpy(batched["E"]), _as_real_numpy(dos["E"]))
        _assert_reference_close("rho_sum", batched["rho_sum"], rho_sum)
        _assert_reference_close("rho2_sum", batched["rho2_sum"], rho2_sum)
        self.assertTrue(np.any(stable), "No stable DOS bins available for IPR comparison")
        _assert_reference_close(
            "ipr",
            _as_numpy(batched["ipr"])[stable],
            expected_ipr[stable],
        )

    def test_runner_hkpm_ipr_uses_compute_ipr_result(self):
        run_ipr = _run_ipr()
        args = _args("ordered")
        args.max_moment = 5
        args.kpm_moments = 11
        args.nvecs = 3
        args.grid_size = 4
        args.ipr_threshold = 0.25

        class FakeHessian:
            shape = (8, 8)
            phonon_half_indices = np.array([0, 1, 2, 3])

        class FakeLanczosHKPM:
            calls = []

            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def compute_ipr(self, **kwargs):
                self.calls.append((self.kwargs, kwargs))
                return {
                    "E": np.array([1.0, 2.0, 3.0, 4.0]),
                    "rho_sum": np.array([0.1, 0.5, 1.0, 2.0]),
                    "rho2_sum": np.array([0.01, 0.25, 0.5, 1.0]),
                    "ipr": np.array([1.0, 1.0, 0.5, 0.25]),
                    "runtime": {"init": 0.1, "cheb": 0.2},
                    "metadata": {"batch_size": 10000},
                }

        class FakeRun:
            LanczosHKPM = FakeLanczosHKPM

            @staticmethod
            def _construct_hessian_operator(args, phonon, field, g, field_gpu=None):
                return FakeHessian()

            @staticmethod
            def symplecticJ(N, dtype, backend):
                return object()

            @staticmethod
            def _hkpm_metadata(args, phonon, field, H_operator, projector, J):
                return {
                    "backend": args.backend,
                    "method": args.method,
                    "H_shape": H_operator.shape,
                    "projector_type": type(projector).__name__,
                }

        old_run = run_ipr.RUN
        try:
            run_ipr.RUN = FakeRun
            result = run_ipr._solve_hkpm_ipr(
                args,
                phonon=[0, 1, 2, 3],
                field=object(),
                field_gpu=None,
                g=1.0,
            )
        finally:
            run_ipr.RUN = old_run

        construct_kwargs, compute_kwargs = FakeLanczosHKPM.calls[-1]
        self.assertTrue(hasattr(construct_kwargs["projector"], "indices"))
        self.assertEqual(construct_kwargs["projector_names"], "phonon")
        np.testing.assert_array_equal(
            _as_numpy(construct_kwargs["projector"].indices),
            np.array([0, 1, 2, 3]),
        )
        self.assertEqual(compute_kwargs["M"], args.max_moment)
        self.assertEqual(compute_kwargs["nvecs"], args.nvecs)
        self.assertEqual(compute_kwargs["seed"], args.seed)
        self.assertEqual(compute_kwargs["grid_size"], args.grid_size)

        np.testing.assert_allclose(result["E"], np.array([1.0, 2.0, 3.0, 4.0]))
        np.testing.assert_allclose(result["ipr"], np.array([0.0, 1.0, 0.5, 0.25]))
        np.testing.assert_allclose(result["rho_site_sum"], np.array([0.1, 0.5, 1.0, 2.0]))
        np.testing.assert_allclose(result["rho_site_square_sum"], np.array([0.01, 0.25, 0.5, 1.0]))
        self.assertEqual(result["coarse_grain"], {"num_indices": 4})
        self.assertEqual(result["metadata"]["ipr"]["effective_moments"], args.max_moment)
        self.assertEqual(result["ipr_result"]["metadata"]["ipr"]["effective_moments"], args.max_moment)


if __name__ == "__main__":
    unittest.main()
