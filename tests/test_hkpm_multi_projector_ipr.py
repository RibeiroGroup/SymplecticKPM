import unittest
from types import SimpleNamespace

import numpy as np

from core.hkpm import LanczosHKPM
from core.projector import IndicesProjector
from run_wco6 import run_ipr


def _protocol_worker(connection, fail):
    if fail:
        connection.send(("error", "test failure"))
    else:
        connection.send(("scale", 0.5))
        scale = connection.recv()
        connection.send(("result", scale))
    connection.close()


class _FakeHKPM:
    xp = np
    dtype = np.complex128
    hessian_shape = 16
    Hw_scalar = 1.0
    _ipr_local_moment = LanczosHKPM._ipr_local_moment

    def _init_transform_probes(self, probes):
        return np.asarray(probes)

    def _rstep(self, probes):
        return 0.25 * probes


class TestMultiProjectorIPR(unittest.TestCase):
    def test_wco6_groups_molecules_and_polarization_pairs(self):
        matter = SimpleNamespace(
            molecule_species=np.array([0, 1]),
            species=("WCO6", "W13CO6"),
        )
        hessian = SimpleNamespace(
            N_phonon=6,
            phonon_half_indices=np.arange(6),
            photon_half_indices=np.arange(6, 10),
            shape=(20, 20),
            dtype=np.complex128,
        )

        channels = run_ipr._ipr_projectors(
            SimpleNamespace(backend="numpy"),
            matter,
            hessian,
        )

        self.assertEqual(channels["matter"][1], 3)
        self.assertEqual(channels["WCO6"][1], 3)
        self.assertEqual(channels["W13CO6"][1], 3)
        self.assertEqual(channels["photon"][1], 2)
        np.testing.assert_array_equal(
            channels["photon"][0].indices,
            np.array([6, 8, 7, 9]),
        )

    def test_partitioned_sums_match_unpartitioned_with_overlap_and_empty_workers(self):
        class NonzeroHKPM(_FakeHKPM):
            def _rstep(self, probes):
                half = self.hessian_shape // 2
                return 0.2j * np.concatenate([probes[half:], -probes[:half]])

        parameters = dict(
            M=5, nvecs=3, seed=7, batch_size=2, grid_size=24,
            projector=[IndicesProjector(16, np.arange(6)),
                       IndicesProjector(16, np.arange(3)),
                       IndicesProjector(16, np.arange(6, 8))],
            projector_names=["matter", "species", "photon"],
            group_size=[3, 3, 2], calculate_ipr=False,
        )
        baseline = LanczosHKPM.compute_ipr(NonzeroHKPM(), **parameters)
        self.assertTrue(np.any(baseline["channels"]["matter"]["rho_sum"]))
        for count in (2, 5):
            parts = [LanczosHKPM.compute_ipr(
                NonzeroHKPM(), group_partition=(rank, count), **parameters
            ) for rank in range(count)]
            self.assertEqual(sum(p["metadata"]["num_unique_groups"] for p in parts), 3)
            runner_parts = []
            for part in parts:
                channels = {
                    name: dict(channel["metadata"], E=part["E"], E_cm=part["E"],
                               rho_sum=channel["rho_sum"], rho2_sum=channel["rho2_sum"])
                    for name, channel in part["channels"].items()
                }
                runner_parts.append(dict(
                    rho_by_projector=channels, runtime=part["runtime"],
                    metadata={"rho_reconstruction": dict(
                        channels={name: dict(channel["metadata"]) for name, channel in part["channels"].items()},
                        num_unique_groups=part["metadata"]["num_unique_groups"],
                    )},
                ))
            merged = run_ipr._merge_gpu_ipr_results(runner_parts, list(range(count)))
            for name, expected in baseline["channels"].items():
                actual = merged["rho_by_projector"][name]
                for key in ("rho_sum", "rho2_sum"):
                    np.testing.assert_allclose(actual[key], expected[key], atol=1e-14)
                for key in ("num_groups", "num_indices", "available"):
                    self.assertEqual(actual[key], expected["metadata"][key])

    def test_spawned_worker_protocol_and_failure(self):
        import multiprocessing as mp
        context = mp.get_context("spawn")
        for fail in (False, True):
            parent, child = context.Pipe()
            process = context.Process(target=_protocol_worker, args=(child, fail))
            process.start()
            child.close()
            try:
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "test failure"):
                        run_ipr._receive_workers([(process, parent)], "scale")
                else:
                    self.assertEqual(run_ipr._receive_workers([(process, parent)], "scale"), [0.5])
                    parent.send(0.25)
                    self.assertEqual(run_ipr._receive_workers([(process, parent)], "result"), [0.25])
            finally:
                parent.close()
                process.join(timeout=10)
                if process.is_alive():
                    process.terminate()
                    process.join()
                self.assertEqual(process.exitcode, 0)

    def test_invalid_partition(self):
        for partition in ((-1, 2), (2, 2), (0, 0), (0.5, 2)):
            with self.assertRaises(ValueError):
                LanczosHKPM.compute_ipr(
                    _FakeHKPM(), M=3, nvecs=2, seed=1,
                    projector=IndicesProjector(16, np.arange(3)),
                    group_partition=partition,
                )

    def test_multi_projector_matches_separate_calls(self):
        hkpm = _FakeHKPM()
        projectors = [
            IndicesProjector(16, np.arange(6)),
            IndicesProjector(16, np.arange(3)),
            IndicesProjector(16, np.arange(3, 6)),
            IndicesProjector(16, np.arange(6, 8)),
        ]
        names = ["matter", "WCO6", "W13CO6", "photon"]
        group_sizes = [3, 3, 3, 1]
        parameters = {
            "M": 4,
            "nvecs": 3,
            "seed": 7,
            "batch_size": 2,
            "grid_size": 24,
        }

        combined = LanczosHKPM.compute_ipr(
            hkpm,
            projector=projectors,
            projector_names=names,
            group_size=group_sizes,
            **parameters,
        )

        self.assertEqual(combined["metadata"]["num_unique_groups"], 4)
        for projector, name, group_size in zip(projectors, names, group_sizes):
            separate = LanczosHKPM.compute_ipr(
                hkpm,
                projector=projector,
                projector_names=name,
                group_size=group_size,
                **parameters,
            )
            for key in ("rho_sum", "rho2_sum", "ipr"):
                np.testing.assert_array_equal(
                    combined["channels"][name][key],
                    separate[key],
                )


if __name__ == "__main__":
    unittest.main()
