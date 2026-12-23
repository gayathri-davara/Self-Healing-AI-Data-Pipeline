"""GPU utilisation sampling. Never raises: returns '' when no reading is possible."""
import shutil
import subprocess


class GpuMeter:
    def __init__(self, every=10):
        self.every, self.calls, self.last = every, 0, ""
        self.nvml = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nvml = (pynvml, pynvml.nvmlDeviceGetHandleByIndex(0))
        except Exception:
            self.nvml = None
        self.smi = shutil.which("nvidia-smi") if self.nvml is None else None

    def read(self):
        """Utilisation in percent. Sampled every `every` calls, else the last value."""
        self.calls += 1
        if (self.calls - 1) % self.every:
            return self.last
        try:
            if self.nvml:
                lib, handle = self.nvml
                self.last = lib.nvmlDeviceGetUtilizationRates(handle).gpu
            elif self.smi:
                out = subprocess.run(
                    [self.smi, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=2).stdout
                self.last = int(out.split()[0])
        except Exception:
            self.last = ""
        return self.last
