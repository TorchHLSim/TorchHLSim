"""End-to-end HEFT runtime benchmark for example 3."""

import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
import uuid

from examples import example_common
from examples.example_common import (
    ROOT, file_hash, prepare_dataset, provenance,
    timed_command, verify_result,
)
from tools.saga_benchmark import run as saga_run


def saga_python():
    """Prepare the pinned SAGA environment outside the timed benchmark."""
    print("Preparing or verifying the pinned SAGA environment...", flush=True)
    saga_run.prepare_saga()
    cache = saga_run.CACHE_DIR
    python = cache / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        raise FileNotFoundError(
            f"The SAGA interpreter is missing after environment preparation: {python}"
        )
    subprocess.run([str(python), "-c", "import saga"], check=True)
    return python


def run_benchmark(dataset, output_root, batch_sizes, repetitions=3, workers=4,
                  devices=("cpu", "cuda"), saga_workers=4):
    import torch
    import torch_geometric

    dataset = Path(dataset).resolve()
    if not batch_sizes or any(type(size) is not int or size < 1 for size in batch_sizes):
        raise ValueError("Batch sizes must be positive integers.")
    if len(set(batch_sizes)) != len(batch_sizes):
        raise ValueError("Batch sizes must be distinct.")
    if type(workers) is not int or workers < 0:
        raise ValueError("Pipeline workers must be a non-negative integer.")
    if any(type(value) is not int or value < 1 for value in (repetitions, saga_workers)):
        raise ValueError("Repetitions and worker counts must be positive integers.")
    if not devices or len(set(devices)) != len(devices) or any(device not in ("cpu", "cuda") for device in devices):
        raise ValueError("Devices must be distinct values from cpu and cuda.")
    if "cuda" in devices and not torch.cuda.is_available():
        raise RuntimeError("CUDA measurement requested, but PyTorch cannot access CUDA.")
    manifest_path = dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = manifest["provenance"]["config"]
    prepare_dataset(dataset, config)
    expected_names = {path.name for path in dataset.glob("*.ini")}
    saga_interpreter = saga_python()
    saga_python_version = subprocess.run(
        [str(saga_interpreter), "-c", "import sys; print(sys.version)"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    revision, dirty = example_common.git_provenance()
    dataset_arg = os.path.relpath(dataset, ROOT)
    run_dir = Path(output_root) / f"run-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONIOENCODING"] = "utf-8"
    records = []
    jobs = [("torchhlsim", device, size) for size in batch_sizes for device in devices]
    jobs.append(("saga", "cpu", None))
    for repetition in range(1, repetitions + 1):
        shift = ((repetition - 1) * len(jobs)) // repetitions
        for system, device, size in jobs[shift:] + jobs[:shift]:
            if system == "torchhlsim":
                stem = f"torchhlsim-{device}-batch{size}-repeat{repetition}"
                result = run_dir / f"{stem}.json"
                command = [
                    sys.executable, str(ROOT / "simulate.py"),
                    "--dag-dir", dataset_arg, "--algorithm", "heft", "--policy", "insertion",
                    "--device", device, "--pipeline-workers", str(workers),
                    "--batch-size", str(size), "--output", str(result.resolve()),
                ]
            else:
                stem = f"saga-heft-repeat{repetition}"
                result = run_dir / f"{stem}.csv"
                command = [
                    str(saga_interpreter), str(saga_run.BENCHMARK),
                    "--dataset", dataset_arg, "--workers", str(saga_workers), "--output", str(result.resolve()),
                ]
            print(f"Running {stem}...", flush=True)
            seconds = timed_command(command, run_dir / f"{stem}.log", env=env)
            verify_result(result, system, expected_names)
            record = {"system": system, "device": device, "batch_size": size,
                      "repeat": repetition, "seconds": seconds}
            records.append(record)
            with (run_dir / "timings.partial.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(record) + "\n")
    prepare_dataset(dataset, config)
    summary = {
        "dataset_sha256": manifest["dataset_sha256"],
        "dag_count": manifest["count"],
        "batch_sizes": batch_sizes,
        "devices": list(devices),
        "repetitions": repetitions,
        "workers": workers,
        "saga_workers": saga_workers,
        "algorithm": "heft",
        "policy": "insertion",
        "pipeline": workers > 0,
        "saga_revision": saga_run.SAGA_REVISION,
        "saga_python_version": saga_python_version,
        "torchhlsim_revision": revision,
        "tracked_worktree_dirty": dirty,
        "benchmark_sha256": file_hash(Path(__file__)),
        "example_common_sha256": file_hash(Path(example_common.__file__)),
        "python_version": sys.version,
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "pytorch_version": torch.__version__,
        "torch_geometric_version": torch_geometric.__version__,
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if "cuda" in devices and torch.cuda.is_available() else None,
        "records": records,
    }
    with (run_dir / "timings.json").open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
        file.write("\n")
    return run_dir


def plot_benchmark(run_dir):
    import matplotlib.pyplot as plt
    import numpy as np

    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "timings.json").read_text(encoding="utf-8"))
    sizes = summary["batch_sizes"]
    devices = summary["devices"]
    records = summary["records"]
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    positions = np.arange(len(sizes))
    width = 0.7 / len(devices)
    colors = {"cpu": "#3974a8", "cuda": "#d68d33"}
    for index, device in enumerate(devices):
        values = [
            [r["seconds"] for r in records if r["system"] == "torchhlsim"
             and r["device"] == device and r["batch_size"] == size]
            for size in sizes
        ]
        if any(len(group) != summary["repetitions"] for group in values):
            raise ValueError(f"Incomplete timing records for {device}.")
        x = positions + (index - (len(devices) - 1) / 2) * width
        ax.bar(x, [statistics.median(group) for group in values], width=width,
               color=colors[device], label=f"TorchHLSim {device.upper()}")
        if summary["repetitions"] > 1:
            for position, group in zip(x, values):
                ax.scatter([position] * len(group), group, color="black", s=9, zorder=3)
    saga_values = [r["seconds"] for r in records if r["system"] == "saga"]
    if len(saga_values) != summary["repetitions"]:
        raise ValueError("Incomplete SAGA timing records.")
    ax.axhline(statistics.median(saga_values), color="#4d4d4d", linestyle="--",
               label="SAGA HEFT (CPU)")
    ax.set_yscale("linear")
    ax.set_ylim(bottom=0)
    ax.set_ylabel("End-to-end wall time (s)")
    ax.set_xlabel("TorchHLSim maximum batch size")
    ax.set_xticks(positions, [str(size) for size in sizes])
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=len(devices) + 1)
    with plt.rc_context({"svg.fonttype": "none", "pdf.fonttype": 42}):
        for extension in ("svg", "pdf", "png"):
            fig.savefig(run_dir / f"runtime.{extension}", dpi=1200)
    return fig
