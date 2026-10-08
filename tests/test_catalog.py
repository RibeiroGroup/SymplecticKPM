import argparse
from contextlib import redirect_stdout
import io
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from catalog import Catalog, ResultEntry, configuration_id, source_identity
from catalog.__main__ import main
from run_wco6 import run, run_ipr


def _concurrent_save(root, config, value):
    ResultEntry(root, config).save(value)


class TestCatalog(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = dict(observable="ldos", method="lanczos-fft", moments=64,
                           nvecs=16, seed=2, nufft_eps=1e-5, source={"commit": "test"})

    def entry(self, **changes):
        return ResultEntry(self.root, {**self.config, **changes}, study="convergence", label="control")

    def test_hash_is_order_independent_and_rejects_nonfinite_values(self):
        self.assertEqual(configuration_id(self.config), configuration_id(dict(reversed(list(self.config.items())))))
        with self.assertRaises(ValueError):
            configuration_id({"tolerance": float("nan")})

    def test_round_trip_lookup_ambiguity_and_no_array_loading_during_find(self):
        first = self.entry()
        first.save({"moments": [1, 2, 3]})
        self.entry(nvecs=32).save({"moments": [4, 5, 6]})
        catalog = Catalog(self.root)
        with patch("catalog.storage.pickle.load", side_effect=AssertionError("Loaded arrays")):
            self.assertEqual(len(catalog.find(study="convergence")), 2)
            self.assertEqual(len(catalog.find(nvecs=32)), 1)
        self.assertEqual(catalog.load_one(id=first.id), {"moments": [1, 2, 3]})
        with self.assertRaisesRegex(ValueError, "differing settings: nvecs"):
            catalog.load_one(observable="ldos")
        with self.assertRaises(LookupError):
            catalog.load_one(seed=99)

    def test_force_is_scoped_to_one_configuration_and_labels_do_not_change_id(self):
        first, second = self.entry(), self.entry(nvecs=32)
        first.save("original")
        second.save("other")
        first.save("ignored")
        self.assertEqual(Catalog(self.root).load_one(id=first.id), "original")
        relabeled = ResultEntry(self.root, self.config, study="another")
        self.assertEqual(first.id, relabeled.id)
        first.save("replacement", force=True)
        self.assertEqual(Catalog(self.root).load_one(id=first.id), "replacement")
        self.assertEqual(Catalog(self.root).load_one(id=second.id), "other")

    def test_explicit_pickle_is_prefix_and_legacy_file_is_preserved(self):
        legacy = self.root / "control.pkl"
        legacy.write_bytes(pickle.dumps({"old": "data"}))
        original = legacy.read_bytes()
        for observable in ("ldos", "ipr"):
            entry = ResultEntry(legacy, {**self.config, "observable": observable})
            self.assertFalse(entry.exists())
            entry.save(observable)
            self.assertTrue(entry.path.name.startswith(f"control-{observable}-"))
        self.assertEqual(legacy.read_bytes(), original)
        self.assertEqual(len(Catalog(self.root).find()), 2)

    def test_failed_force_write_preserves_previous_result(self):
        entry = self.entry()
        entry.save("original")
        with self.assertRaises((AttributeError, pickle.PicklingError)):
            entry.save(lambda: None, force=True)
        self.assertEqual(Catalog(self.root).load_one(), "original")
        self.assertFalse(list(self.root.glob(".catalog-*")))

    def test_missing_sidecars_can_be_rebuilt_without_loading_payload(self):
        entry = self.entry()
        entry.save([1, 2, 3])
        entry.path.with_suffix(".json").unlink()
        catalog = Catalog(self.root)
        self.assertEqual(catalog.find(), [])
        self.assertEqual(catalog.rebuild()["rebuilt"], [str(entry.path)])
        self.assertEqual(catalog.load_one(), [1, 2, 3])
        entry.path.with_suffix(".json").unlink()
        self.assertTrue(entry.exists())
        self.assertEqual(len(catalog.find()), 1)

    def test_mismatched_sidecar_and_truncated_result_are_rejected(self):
        entry = self.entry()
        entry.save("value")
        sidecar = entry.path.with_suffix(".json")
        metadata = json.loads(sidecar.read_text())
        metadata["config"]["nvecs"] = 999
        sidecar.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, "Invalid catalog metadata"):
            Catalog(self.root).find()
        self.assertTrue(entry.exists())  # repair from authoritative embedded header
        entry.path.write_bytes(entry.path.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            entry.exists()

    def test_concurrent_writers_preserve_distinct_results(self):
        context = multiprocessing.get_context("fork")
        configs = [self.config, self.config, {**self.config, "nvecs": 32}]
        workers = [context.Process(target=_concurrent_save, args=(self.root, config, i))
                   for i, config in enumerate(configs)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=10)
            self.assertEqual(worker.exitcode, 0)
        catalog = Catalog(self.root)
        self.assertEqual(len(catalog.find()), 2)
        self.assertIn(catalog.load_one(nvecs=16), (0, 1))
        self.assertEqual(catalog.load_one(nvecs=32), 2)

    def test_cli_filters(self):
        self.entry().save("value")
        output = io.StringIO()
        with patch("sys.argv", ["catalog", "find", "--root", str(self.root),
                                "--study", "convergence", "--moments", "64",
                                "--where", "nufft_eps=1e-5", "--json"]), redirect_stdout(output):
            main()
        self.assertEqual(len(json.loads(output.getvalue())), 1)

    def test_source_fingerprint_includes_untracked_edits_but_not_results(self):
        (self.root / "solver.py").write_text("answer = 1\n")
        first = source_identity(self.root)
        (self.root / "result.pkl").write_bytes(b"data")
        self.assertEqual(first, source_identity(self.root))
        (self.root / "solver.py").write_text("answer = 2\n")
        self.assertNotEqual(first, source_identity(self.root))

    def test_both_runner_clis_share_an_output_prefix_without_colliding(self):
        repo = Path(__file__).resolve().parents[1]
        common = ["-m", "symplectic", "-N", "2", "-c", "1", "1", "-s", "2", "-g", "1",
                  "--kpm-moments", "16", "-O", str(self.root / "control.pkl"),
                  "--study", "smoke"]
        for script, extra in [("run.py", []), ("run_ipr.py", ["--batch-size", "4", "--grid-size", "32"])]:
            command = [sys.executable, str(repo / "src" / "run_wco6" / script), *common, *extra]
            for attempt in range(2):
                with self.subTest(script=script, attempt=attempt):
                    completed = subprocess.run(
                        command, capture_output=True, text=True, timeout=60,
                        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                    )
                    self.assertEqual(completed.returncode, 0, completed.stderr)
                    self.assertIn("Skip existing" if attempt else "Wrote", completed.stdout)
        catalog = Catalog(self.root)
        self.assertEqual(len(catalog.find(study="smoke")), 2)
        self.assertIn("omega", catalog.load_one(observable="ldos"))
        self.assertIn("rho_by_projector", catalog.load_one(observable="ipr"))


class TestRunnerCatalogConfiguration(unittest.TestCase):
    def args(self, module=run):
        argv = ["runner", "-m", "lanczos-fft", "-N", "3", "-s", "2", "-g", "100",
                "--max-field-freq", "5000"]
        if module is run_ipr:
            argv += ["--batch-size", "10"]
        with patch("sys.argv", argv):
            return module.parse_args()

    def test_every_numerical_and_physical_setting_changes_identity(self):
        args = self.args()
        original = run._catalog_entry(args).id
        for key, value in dict(kpm_moments=6000, nvecs=32, nufft_eps=1e-3,
                               sqrt_lanczos_process="single", x_coordinate=0.0,
                               ignore_V=False, seed=3, dipole_moment=2.0,
                               frequency_disorder_std_cm=1e-9, precision="single",
                               coupling_strength_cm=101.0, kx_index=2,
                               composition=[1, 2]).items():
            with self.subTest(key=key):
                changed = argparse.Namespace(**{**vars(args), key: value})
                self.assertNotEqual(original, run._catalog_entry(changed).id)

    def test_defaults_and_explicit_effective_settings_match(self):
        args = self.args(run_ipr)
        before = run_ipr._catalog_entry(args)
        args.composition = before.config["composition"]
        args.x_coordinate = before.config["x_coordinate"]
        args.cavity_freq_cutoff = args.max_field_freq
        args.max_moment = args.kpm_moments
        args.dipole_kvec_ratio = 99
        args.output, args.study, args.label, args.force = "elsewhere", "study", "label", True
        self.assertEqual(before.id, run_ipr._catalog_entry(args).id)

    def test_observable_and_ipr_settings_separate_results(self):
        args = self.args(run_ipr)
        original = run_ipr._catalog_entry(args).id
        ldos_args = self.args()
        ldos_args.kpm_moments = args.kpm_moments
        self.assertNotEqual(original, run._catalog_entry(ldos_args).id)
        for key, value in dict(grid_size=1000, batch_size=20, max_moment=100).items():
            with self.subTest(key=key):
                changed = argparse.Namespace(**{**vars(args), key: value})
                self.assertNotEqual(original, run_ipr._catalog_entry(changed).id)


if __name__ == "__main__":
    unittest.main()
