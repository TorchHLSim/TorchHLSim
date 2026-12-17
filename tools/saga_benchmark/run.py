"""Prepare the pinned SAGA environment and run the HEFT benchmark."""

import os
from pathlib import Path
import subprocess
import sys


SAGA_URL = "https://github.com/ANRGUSC/saga.git"
SAGA_VERSION = "v2.1.0"
SAGA_REVISION = "29defc0f2ef3532c89b8d29de38385ac9e026db6"
CACHE_DIR = Path.home() / ".cache" / "torchhlsim-saga-benchmark" / SAGA_REVISION
BENCHMARK = Path(__file__).with_name("heft.py")


def run_command(command, **kwargs):
    try:
        return subprocess.run(command, check=True, **kwargs)
    except FileNotFoundError as exc:
        raise RuntimeError(f"Required command not found: {command[0]}") from exc


def prepare_saga():
    if not CACHE_DIR.exists():
        CACHE_DIR.parent.mkdir(parents=True, exist_ok=True)
        run_command(["git", "clone", "--no-checkout", SAGA_URL, str(CACHE_DIR)])
        run_command(["git", "-C", str(CACHE_DIR), "checkout", "--detach", SAGA_REVISION])

    revision = run_command(
        ["git", "-C", str(CACHE_DIR), "rev-parse", "HEAD"],
        capture_output=True, text=True,
    ).stdout.strip()
    if revision != SAGA_REVISION:
        raise RuntimeError(f"SAGA cache has revision {revision}, expected {SAGA_REVISION}: {CACHE_DIR}")
    changes = run_command(
        ["git", "-C", str(CACHE_DIR), "status", "--porcelain"],
        capture_output=True, text=True,
    ).stdout
    if changes:
        raise RuntimeError(f"SAGA cache contains modifications or untracked files: {CACHE_DIR}\n{changes}")

    run_command(["uv", "sync", "--project", str(CACHE_DIR), "--frozen", "--no-dev",
                 "--python", "3.12"])


def main():
    if len(sys.argv) == 1 or "--help" in sys.argv[1:] or "-h" in sys.argv[1:]:
        print(
            "Run the pinned SAGA HEFT benchmark.\n"
            "Usage: python tools/saga_benchmark/run.py --dataset DIR --output FILE "
            "[--workers N] [--limit N] [--zero-cost-replacement VALUE]\n"
            "Requires git and uv; the first run downloads SAGA and its dependencies."
        )
        return

    prepare_saga()
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = "0"
    print(f"SAGA version={SAGA_VERSION} revision={SAGA_REVISION} cache={CACHE_DIR}", flush=True)
    run_command(
        ["uv", "run", "--project", str(CACHE_DIR), "--frozen", "--no-sync",
         "python", str(BENCHMARK), *sys.argv[1:]],
        env=env,
    )


if __name__ == "__main__":
    main()
