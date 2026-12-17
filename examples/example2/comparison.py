"""Run scheduling algorithms on the example 2 dataset and analyze their results."""

import json
import os
from pathlib import Path
import platform
import sys
import time
import uuid

from examples import example_common
from tools import analyze_results


ALGORITHMS = ("heft", "cpop", "lookahead", "peft", "ppts", "ippts")


def run_comparison(dataset, config, output_root, batch_size=4096, workers=4, device="cuda"):
    import torch
    import torch_geometric

    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Batch size must be a positive integer.")
    if type(workers) is not int or workers < 0:
        raise ValueError("Pipeline workers must be a non-negative integer.")
    if device not in ("cpu", "cuda"):
        raise ValueError("Device must be cpu or cuda.")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but PyTorch cannot access CUDA.")

    dataset = Path(dataset).resolve()
    print("Preparing or verifying the dataset...", flush=True)
    manifest = example_common.prepare_dataset(dataset, config)
    expected_names = {path.name for path in dataset.glob("*.ini")}
    dataset_arg = os.path.relpath(dataset, example_common.ROOT)
    revision, dirty = example_common.git_provenance()

    run_dir = Path(output_root) / f"comparison-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    results_dir = run_dir / "results"
    results_dir.mkdir()
    print(f"Dataset: {manifest['count']} DAGs; SHA-256: {manifest['dataset_sha256']}", flush=True)
    print(f"Run directory: {os.path.relpath(run_dir, example_common.ROOT)}", flush=True)
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONIOENCODING"] = "utf-8"
    records = []
    for algorithm in ALGORITHMS:
        result = results_dir / f"{algorithm}.json"
        command = [
            sys.executable, str(example_common.ROOT / "simulate.py"),
            "--dag-dir", dataset_arg, "--algorithm", algorithm, "--policy", "insertion",
            "--device", device, "--pipeline-workers", str(workers),
            "--batch-size", str(batch_size), "--output", str(result.resolve()),
        ]
        if algorithm == "lookahead":
            print(
                "Running LOOKAHEAD... This algorithm can take substantially longer "
                "than the others, especially for larger DAGs.",
                flush=True,
            )
        else:
            print(f"Running {algorithm.upper()}...", flush=True)
        seconds = example_common.timed_command(command, run_dir / f"{algorithm}.log", env=env)
        example_common.verify_result(
            result, "torchhlsim", expected_names, expected_algorithm=algorithm,
            expected_device=device, expected_scheduler="insertion",
        )
        records.append({"algorithm": algorithm, "seconds": seconds})
        print(f"Completed {algorithm.upper()} ({seconds:.1f} s).", flush=True)

    print("Verifying the dataset after simulation...", flush=True)
    if example_common.prepare_dataset(dataset, config) != manifest:
        raise ValueError("Dataset manifest changed during the comparison.")

    analysis_dir = run_dir / "analysis"
    command = [
        sys.executable, str(Path(analyze_results.__file__).resolve()), str(results_dir.resolve()),
        "--output-dir", str(analysis_dir.resolve()), "--scheduler", "insertion",
        "--device", device, "--dag-dir", dataset_arg, "--algorithm-order", *ALGORITHMS,
    ]
    print("Analyzing the completed results...", flush=True)
    example_common.timed_command(command, run_dir / "analysis.log", env=env)
    summary = {
        "dataset_sha256": manifest["dataset_sha256"],
        "dag_count": manifest["count"],
        "algorithms": list(ALGORITHMS),
        "device": device,
        "batch_size": batch_size,
        "pipeline_workers": workers,
        "policy": "insertion",
        "torchhlsim_revision": revision,
        "tracked_worktree_dirty": dirty,
        "comparison_sha256": example_common.file_hash(Path(__file__)),
        "example_common_sha256": example_common.file_hash(Path(example_common.__file__)),
        "analysis_sha256": example_common.file_hash(Path(analyze_results.__file__)),
        "python_version": sys.version,
        "platform": platform.platform(),
        "pytorch_version": torch.__version__,
        "torch_geometric_version": torch_geometric.__version__,
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "records": records,
    }
    with (run_dir / "comparison.json").open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
        file.write("\n")
    return run_dir
