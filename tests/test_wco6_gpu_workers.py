import multiprocessing as mp
import os
import unittest

from run_wco6.run_ipr import _receive_workers


def _crash_worker(connection):
    os._exit(7)


class GPUWorkerTests(unittest.TestCase):
    def test_worker_crash_reports_exit_code_and_phase(self):
        context = mp.get_context("spawn")
        parent, child = context.Pipe()
        process = context.Process(
            target=_crash_worker, args=(child,), name="ipr-gpu-1"
        )
        process.start()
        child.close()
        try:
            with self.assertRaisesRegex(
                RuntimeError, "ipr-gpu-1 exited with code 7 while waiting for scale"
            ):
                _receive_workers([(process, parent)], "scale")
        finally:
            parent.close()
            process.join(timeout=10)
            if process.is_alive():
                process.terminate()
                process.join()


if __name__ == "__main__":
    unittest.main()
