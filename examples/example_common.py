"""Shared fixed-seed dataset and result-validation utilities for the examples."""

import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
GENERATOR_DIR = ROOT / "tools" / "dag_generator"
sys.path.insert(0, str(GENERATOR_DIR))
from tools.dag_generator import dag_generator


def display_path(path):
    """Repository-relative path for messages, avoiding local directory names."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).name


def git_provenance():
    """Return the project's Git revision and tracked-worktree status, if available."""
    if not os.path.lexists(ROOT / ".git"):
        print("Git metadata is unavailable; project revision and worktree status are unknown.", flush=True)
        return None, None

    def git(*args):
        try:
            return subprocess.run(
                ["git", "-C", str(ROOT), *args], check=True, capture_output=True, text=True,
            ).stdout
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Git provenance failed: {exc.stderr.strip()}") from exc

    top_level = Path(git("rev-parse", "--show-toplevel").strip()).resolve()
    if top_level != ROOT.resolve():
        raise RuntimeError("Git resolved a different repository root than the TorchHLSim project.")
    revision = git("rev-parse", "HEAD").strip()
    dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    return revision, dirty


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def provenance(config):
    if type(config.get("seed")) is not int:
        raise ValueError("The dataset seed must be a fixed integer.")
    return {
        "config": config,
        "python_version": sys.version,
        "generator_sha256": file_hash(Path(dag_generator.__file__)),
        "workflows_sha256": file_hash(Path(dag_generator.workflows.__file__)),
    }


def dataset_digest(dataset, config):
    expected = {
        name for name, _ in dag_generator.batch_items(
            config["parameters"], config["graphs_per_combination"], config["mode"]
        )
    }
    actual = {path.name for path in dataset.glob("*.ini")}
    if actual != expected:
        raise ValueError(
            f"Dataset file names differ: expected {len(expected)}, found {len(actual)}; "
            f"missing {len(expected - actual)}, unexpected {len(actual - expected)}."
        )
    digest = hashlib.sha256()
    for name in sorted(expected):
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(file_hash(dataset / name)))
    return len(expected), digest.hexdigest()


def prepare_dataset(dataset, config):
    """Generate a fresh dataset once, or verify its provenance and all file bytes."""
    dataset = Path(dataset)
    manifest_path = dataset / "manifest.json"
    expected_provenance = provenance(config)
    if dataset.exists():
        if not manifest_path.is_file():
            raise FileExistsError(
                f"Dataset directory exists without a completed manifest: {display_path(dataset)}. "
                "Inspect it or choose a new directory; it will not be overwritten."
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["provenance"] != expected_provenance:
            raise ValueError("Dataset configuration, generator, or Python version differs from its manifest.")
        count, digest = dataset_digest(dataset, config)
        if count != manifest["count"] or digest != manifest["dataset_sha256"]:
            raise ValueError("Dataset content does not match its manifest.")
        return manifest

    dag_generator.generate_batch(config, dataset, display_path(dataset))
    if provenance(config) != expected_provenance:
        raise RuntimeError("Generator or configuration changed while generating the dataset.")
    count, digest = dataset_digest(dataset, config)
    manifest = {
        "provenance": expected_provenance,
        "count": count,
        "dataset_sha256": digest,
    }
    with manifest_path.open("x", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, ensure_ascii=False)
        file.write("\n")
    return manifest


def timed_command(command, log, env=None):
    with log.open("x", encoding="utf-8") as file:
        start = time.perf_counter()
        try:
            subprocess.run(command, cwd=ROOT, env=env, stdout=file, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Benchmark command failed; see {display_path(log)}") from exc
        return time.perf_counter() - start


def verify_result(path, kind, expected_names, expected_algorithm="heft",
                  expected_device=None, expected_scheduler=None):
    if kind == "saga":
        with path.open(encoding="utf-8", newline="") as file:
            names = [row["file"] for row in csv.DictReader(file)]
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
        names = [result["dag"] for result in payload["results"]]
        if (payload["algorithm"] != expected_algorithm or payload["count"] != len(names)
                or (expected_device is not None and payload["device"] != expected_device)
                or (expected_scheduler is not None and payload["scheduler"] != expected_scheduler)):
            raise ValueError(f"Unexpected TorchHLSim result metadata: {path}")
    if len(names) != len(expected_names) or set(names) != expected_names:
        raise ValueError(f"Missing, duplicate, or unexpected DAG results: {path}")
