# SAGA HEFT Comparison Experiment

This is an optional experiment tool, not a runtime dependency of the simulator. It runs SAGA's native HEFT and
adapts Task-Comm inputs to SAGA's task-cost and processor-speed model for an implementation-level comparison.

## Setup and running

Git and [uv](https://docs.astral.sh/uv/getting-started/installation/) are required.
Run from the repository root, for example with a smoke test on one DAG from the literature:

```powershell
python .\tools\saga_benchmark\run.py --dataset .\examples\example1\dags\heft_cpop --output .\saga_smoke.csv --workers 2
```

`--dataset` reads the `*.ini` files in the directory without recursing; `--output` must be a file that does not
exist yet, and its parent directory must already exist. `--workers` defaults to 4; use `--limit` to cap the
number of graphs for a trial run. Graphs are sorted by file name, shuffled with the fixed seed 42, and the first
`limit` are taken. Processes finish in no fixed order, so the CSV row order can also differ. Use a new output path
for every run; if an error occurs mid-run, an incomplete CSV may be left behind and has to be checked and handled
manually.

The first run clones SAGA automatically into `.cache/torchhlsim-saga-benchmark/<commit>` under the user's home
directory, and uv creates a separate Python 3.12 environment. Any existing SAGA project of yours is left alone,
and the SAGA source does not need to be added to this project or to `.gitignore`.
SAGA is pinned to the official release `v2.1.0` of `ANRGUSC/saga`, commit
`29defc0f2ef3532c89b8d29de38385ac9e026db6`, and is never upgraded automatically. Dependencies are installed with
`--frozen` from that version's `uv.lock`. Before running, the tool checks the cached commit and any changes to
non-ignored files. It reports an error, and does not overwrite the source, if the cached source has been modified,
the version does not match or the download was interrupted.
uv manages the `.venv` in the cache and may rebuild the environment when necessary, so do not keep personal files
in it. After checking, you can remove the cache directory yourself and run again. The first setup may need network
access and take a long time; later runs reuse the cache, although the script checks the environment and may still
download missing dependencies.
The launcher sets `PYTHONHASHSEED=0` and prints the versions, the cache path and the Python version actually used.
Keep the terminal log and the CSV so they can be turned into a notebook or other analysis later.

## Model and results

SAGA assigns one compute cost to each task and one speed to each processor; the execution cost of a task on a processor is
**task cost ÷ processor speed**. If the reciprocal of the speed is called the processor cost factor, this can also
be written as task cost × cost factor.

This tool converts the input per-task, per-processor execution-cost matrix into that model:

1. The mean of each row becomes the corresponding SAGA task cost.
2. The speed of each processor is the overall matrix mean ÷ the mean of that processor's column.

For example, for the original matrix `[[10, 20], [30, 40]]`, the task costs are `[15, 35]` and the processor
speeds are `[25/20, 25/30]`. The execution-cost matrix that SAGA then uses is `[[12, 18], [28, 42]]`, which is not
the original matrix. This is an **approximate adaptation** made by this tool; SAGA does not compute the averages
itself, and the original cost of each task on each processor is not guaranteed to be preserved.

The link speed between processors is 1, edge sizes use the original communication costs, and communication on the
same processor is not counted. SAGA adds virtual nodes for multiple entries or exits. Tasks with zero cost,
including virtual nodes, are replaced with `1e-6`; a positive finite value can be set with
`--zero-cost-replacement`. Communication costs may still be zero.

For each graph, the CSV stores the input size, preparation time, scheduling time, makespan, whether it was
validated, the number of zero-cost replacements and the number of virtual nodes. The first 40 graphs after
shuffling are checked for scheduling validity; the others are not.
The terminal's `wall_s` starts once the file list is prepared and ends when the results are written and flushed.
It includes process startup, validation and CSV output, but not the launcher's environment setup or interpreter
startup. `prepare_worker_s` and `schedule_worker_s` are cumulative times across processes, not wall-clock times.
This simulator also computes other metrics, and the models, algorithm details and timing scopes differ, so these
results cannot be used directly as a scheduling-quality comparison between strictly equivalent models.

A fixed random seed does not make different generator sources produce the same data; record the generator source
and version when reproducing an experiment.

This project's simulator is still run separately with `simulate.py`, for example with
`--algorithm heft --policy insertion` on the same directory; see the
[simulation guide](../../SIMULATION.md) for the full command. This tool does not run this project's simulator or
summarize the comparison automatically, so that the statistics and timing method are not fixed before the
experimental design is settled.
