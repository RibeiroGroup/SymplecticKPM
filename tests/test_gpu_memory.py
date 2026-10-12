import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "gpu_memory", Path(__file__).parents[1] / "src/run_wco6/gpu_memory.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Device:
    id = 1
    pci_bus_id = "0000:42:00.0"

    def __init__(self, *args):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


class TestGPUMemory(unittest.TestCase):
    def test_process_filter_peak_and_pool(self):
        pool = SimpleNamespace(used_bytes=lambda: 2 * 1024**2,
                               total_bytes=lambda: 4 * 1024**2)
        cp = SimpleNamespace(cuda=SimpleNamespace(Device=Device),
                             get_default_memory_pool=lambda: pool)
        samples = [8, 3]
        buses = []
        nvml = SimpleNamespace(
            nvmlInit=lambda: None, nvmlShutdown=lambda: None,
            nvmlDeviceGetHandleByPciBusId=lambda bus: buses.append(bus),
            nvmlDeviceGetComputeRunningProcesses=lambda handle: [
                SimpleNamespace(pid=os.getpid(), usedGpuMemory=samples.pop(0) * 1024**2),
                SimpleNamespace(pid=-1, usedGpuMemory=999 * 1024**2),
            ],
        )
        with patch.dict(sys.modules, pynvml=nvml):
            with module.PeakGPUMemoryMonitor(cp, interval=60) as monitor:
                pass
        result = monitor.record({})["metadata"]
        self.assertEqual(result["peak_gpu_memory_mb"], 8)
        self.assertEqual(result["peak_gpu_pool_used_mb"], 2)
        self.assertEqual(result["peak_gpu_pool_reserved_mb"], 4)
        self.assertEqual(buses, [Device.pci_bus_id])
        # LDOS returns an HKPM result object; IPR returns a dictionary.
        ldos_result = SimpleNamespace(metadata={"observable": "ldos"})
        self.assertIs(monitor.record(ldos_result), ldos_result)
        self.assertEqual(ldos_result.metadata["peak_gpu_memory_mb"], 8)
        self.assertEqual(ldos_result.metadata["observable"], "ldos")

    def test_missing_nvml_is_explicit(self):
        cp = SimpleNamespace(cuda=SimpleNamespace(Device=Device),
            get_default_memory_pool=lambda: SimpleNamespace(
                used_bytes=lambda: 0, total_bytes=lambda: 0))
        with patch.dict(sys.modules, pynvml=None):
            with module.PeakGPUMemoryMonitor(cp, interval=60) as monitor:
                pass
        self.assertIsNone(monitor.peak_mb)
        self.assertIsNotNone(monitor.error)
