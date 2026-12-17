import time

import torch


class StageTimer:
    """Print a stage description and its elapsed time, measured with a monotonic clock."""

    def __init__(self, description, device=None):
        self.description = description
        self.device = device
        print(f"Started: {description}", flush=True)
        self.started = time.perf_counter()

    def finish(self):
        if self.device is not None and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = int(time.perf_counter() - self.started)
        print(f"Finished: {self.description} ({elapsed} s)", flush=True)
