"""Sample process GPU memory; all reported sizes are MiB.

Install nvidia-ml-py for NVML measurements. CuPy pool peaks remain available
without NVML, but exclude allocations made directly by other CUDA libraries.
"""

import os
import threading


class PeakGPUMemoryMonitor:
    def __init__(self, cp, interval=0.02):
        self.cp = cp
        self.device_id = cp.cuda.Device().id
        self.interval = interval
        self.peak_mb = None
        self.pool_used_mb = 0.0
        self.pool_reserved_mb = 0.0
        self.error = None
        self._nvml = None
        self._stop = threading.Event()

    def _sample(self):
        # CUDA's current device is thread-local.
        with self.cp.cuda.Device(self.device_id):
            pool = self.cp.get_default_memory_pool()
            self.pool_used_mb = max(self.pool_used_mb, pool.used_bytes() / 1024**2)
            self.pool_reserved_mb = max(self.pool_reserved_mb, pool.total_bytes() / 1024**2)
        if self._nvml is not None:
            try:
                processes = self._nvml.nvmlDeviceGetComputeRunningProcesses(self._handle)
                matches = [p.usedGpuMemory for p in processes if p.pid == os.getpid()]
                if not matches:
                    return  # CUDA may not have created a context yet.
                value = max(matches)
                # Bindings differ in which NVML sentinel constants they expose.
                # usedGpuMemory is an unsigned 64-bit value in the NVML API.
                unavailable = getattr(self._nvml, "NVML_VALUE_NOT_AVAILABLE", 2**64 - 1)
                if value is None or value == unavailable:
                    raise RuntimeError("NVML process memory is unavailable")
                self.peak_mb = max(self.peak_mb or 0.0, value / 1024**2)
            except Exception as exc:
                self.error = str(exc)

    def _run(self):
        while not self._stop.wait(self.interval):
            self._sample()

    def __enter__(self):
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml = pynvml
            # PCI identity respects CUDA_VISIBLE_DEVICES reordering.
            self._handle = pynvml.nvmlDeviceGetHandleByPciBusId(
                self.cp.cuda.Device(self.device_id).pci_bus_id
            )
        except Exception as exc:
            self.error = str(exc)
            if self._nvml is not None:
                self._nvml.nvmlShutdown()
                self._nvml = None
        self._sample()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args):
        self._stop.set()
        self._thread.join()
        self._sample()
        if self._nvml is not None:
            self._nvml.nvmlShutdown()

    def record(self, result):
        if self.peak_mb is None and self.error is None:
            self.error = "NVML did not find this process on the selected GPU"
        metadata = result.metadata if hasattr(result, "metadata") else result.setdefault("metadata", {})
        metadata.update({
            "peak_gpu_memory_mb": self.peak_mb,
            "peak_gpu_pool_used_mb": self.pool_used_mb,
            "peak_gpu_pool_reserved_mb": self.pool_reserved_mb,
            "gpu_memory_measurement": {
                "source": "nvml_process",
                "sample_interval_seconds": self.interval,
                "error": self.error,
            },
        })
        print(f"Sampled peak GPU memory: {self.peak_mb} MiB; "
              f"CuPy pool accounting peak (may include pending allocations): "
              f"{self.pool_reserved_mb:.1f} MiB", flush=True)
        return result
