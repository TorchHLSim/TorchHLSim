# TorchHLSim

TorchHLSim is a Python simulator for list scheduling on heterogeneous
multiprocessor systems. It models tasks and their dependencies as directed
acyclic graphs (DAGs), uses PyTorch tensors to schedule batches of DAGs on CPU
or CUDA, and reports scheduling metrics and optional detailed traces.

The simulator implements [HEFT](https://doi.org/10.1109/71.993206),
[CPOP](https://doi.org/10.1109/71.993206),
[Lookahead](https://doi.org/10.1109/PDP.2010.56),
[PEFT](https://doi.org/10.1109/TPDS.2013.57),
[PPTS](https://doi.org/10.1145/3339186.3339206) and
[IPPTS](https://doi.org/10.1109/TPDS.2020.3041829).
It supports append-only and insertion-based processor scheduling. Tasks can
have different execution costs on each processor, and DAG edges represent
communication costs. TorchHLSim is a simulator: its output describes a schedule,
not the execution of tasks on a real distributed system.

## Requirements

The simulator requires Python, [PyTorch](https://pytorch.org/) and
[PyTorch Geometric](https://pytorch-geometric.readthedocs.io/). The
development environment used for testing includes Python 3.10, PyTorch 2.11
and PyTorch Geometric 2.8; this is not a claim that other versions have been
tested. The requirements file also includes dependencies for the notebooks
and runtime plots.

## Installation

Run all commands from the repository root. Steps 2 to 4 must be run in the
same terminal, with the virtual environment active.

### Step 1: System packages (Ubuntu / Debian only)

```text
sudo apt install python3 python3-venv python3-pip
```

This does not provide a `python` command. It becomes available in step 2.

### Step 2: Create and activate a virtual environment

```text
# Linux
python3 -m venv .venv
source .venv/bin/activate

# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
```

After activation the prompt starts with `(.venv)` and `python` refers to the
environment's interpreter. If `python: command not found` appears in the next
steps, the environment is not active.

### Step 3: Install PyTorch (choose CPU or CUDA)

Install an appropriate PyTorch build for your platform. The following
examples install version 2.11.0, which was used in the development environment;
choose one:

```text
# CPU
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu

# CUDA 12.8
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

The CUDA build also runs on machines without an NVIDIA GPU: PyTorch then
reports CUDA as unavailable and the simulator uses the CPU. The CPU build is
smaller to download but cannot use a GPU. Only one `torch` build can be
installed per environment. The example notebooks select the device
automatically, so either build works without editing them.

For other builds, see the [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/).

### Step 4: Install the remaining requirements

```text
python -m pip install -r requirements.txt
```

The minimum versions in the requirements file are based on the existing
development environment, not on tests of the oldest compatible versions.
Newer versions have not necessarily been tested. The file is not a lockfile
and does not pin transitive dependencies.

The installation steps, unit tests and the three examples were also run in a
fresh virtual environment on Ubuntu 24.04 under WSL2 (Python 3.12.3, PyTorch
2.11.0+cu128, PyTorch Geometric 2.8.1, NumPy 2.5.5, Matplotlib 3.11.2), with
both CPU and CUDA devices. The development environment is an Anaconda
environment on Windows. Native Linux, macOS and Windows virtual environments
created with `venv` have not been tested, and runtimes under WSL2 differ from
native Windows.

Example 3 additionally requires Git; [uv](https://docs.astral.sh/uv/) is
included in the requirements file. Examples 2 and 3 record the project Git
revision and tracked-worktree status when run from a Git checkout. Source
archives do not include Git metadata, so these two fields are recorded as
`null` instead; use a checkout to record the revision.
TorchHLSim itself does not need to be installed as a package; run the commands
below from the repository root.

## Quick start

Run HEFT on the included example DAG using the CPU and insertion scheduling:

```text
python simulate.py --algorithm heft --dag-dir dags --policy insertion --device cpu --pipeline-workers 0 --detailed
```

The command writes `simulation_results/results.json`, creating the directory
if needed. An existing output file at that path is overwritten; use `--output`
to select another path. The default input directory contains one DAG. To see
all command-line options, run `python simulate.py --help`.

### Main options

| Option | Meaning |
| --- | --- |
| `--algorithm` | Required: `heft`, `cpop`, `lookahead`, `peft`, `ppts`, or `ippts`. |
| `--dag-dir` | Directory containing input DAG files; default: `dags`. |
| `--policy` | `append-only` (default) or `insertion` (earliest available gap). |
| `--device` | PyTorch device, such as `cpu` or `cuda`; `auto` selects CUDA when available, otherwise CPU. |
| `--batch-size` | Maximum number of same-shape DAGs per batch; default: 32. |
| `--pipeline-workers` | CPU preparation processes; default: 4. Set to 0 to disable the preparation pipeline. |
| `--output` | Result JSON path; default: `simulation_results/results.json`. |
| `--detailed` | Include the schedule, trace, and algorithm-specific details in the output. |

With the pipeline enabled, CPU worker processes prepare DAGs while the main
process runs the simulation. DAGs are grouped by task and processor counts
after adding any virtual nodes; actual batches may be smaller than the limit.
The quick start disables the pipeline for its single DAG. For larger datasets,
the default pipeline may be useful, but its performance depends on the
workload and hardware.

## Input and output

By default, the simulator reads `*.ini` files in the input directory. Despite
the extension, they use a whitespace-separated Task-Comm format:

```text
// Two tasks and one dependency on two processors
task 1 6 8
task 2 4 5
comm 1 2 3
```

Each `task` line specifies a task ID followed by its execution cost on each
processor, in consistent processor order. A `comm` line specifies a source
task, a destination task and the communication cost. Lines beginning with `//`
are comments. Costs must be non-negative and finite. For multiple entry or
exit tasks, the parser adds zero-cost virtual nodes without changing the input
file. Invalid input, including cycles, is rejected.

The JSON output contains per-DAG makespan, critical-path minimum cost (CP_MIN),
scheduling length ratio (SLR), speedup and average slack, along with dataset
averages for all except CP_MIN. SLR divides makespan by the sum of minimum
execution costs along the path selected using average execution and
communication costs. Speedup divides the smallest single-processor total
execution cost by the makespan. Average slack is computed from paths using the
assigned processors' costs and communication. Virtual nodes participate in
scheduling and the slack average.

With `--detailed`, the output also includes task assignments, start and finish
times, scheduling decisions and algorithm-specific fields. Processor indices
are zero-based; task IDs correspond to the input, with generated IDs for any
virtual tasks.

## Examples

Open the notebooks from a Jupyter environment using the simulator's Python
environment. Run cells in order; saved outputs reflect an earlier execution
until the notebooks are rerun.

1. **Paper examples:** [HEFT and CPOP](examples/example1/heft_cpop_example.ipynb),
   [Lookahead](examples/example1/lookahead_example.ipynb),
   [PEFT and PPTS](examples/example1/peft_ppts_example.ipynb), and
   [IPPTS](examples/example1/ippts_example.ipynb). These use CPU and
   insertion scheduling on small DAGs from the respective algorithm papers.
2. **Scheduling comparison:** [algorithm comparison](examples/example2/algorithm_comparison.ipynb)
   compares six algorithms using insertion scheduling. The default full run
   generates 25,200 DAGs and uses CUDA when available, otherwise CPU. Set
   `PILOT = True` for a smaller workflow check.
3. **Runtime benchmark:** [runtime benchmark](examples/example3/runtime_benchmark.ipynb)
   compares TorchHLSim HEFT on CPU and, when available, CUDA with SAGA HEFT on
   the same input files. Without CUDA, GPU measurements are skipped. The default
   full run generates 252,000 DAGs; set `PILOT = True` for a smaller workflow
   check. SAGA is prepared in a separate environment using Git and uv. The first
   run may download dependencies.

Full experiments can require substantial time and disk space. SAGA uses an
approximation of the input execution-cost matrix, and its output and resource
usage differ from TorchHLSim's. The runtime comparison is therefore not a
strictly equivalent-model speedup.

## Optional tools

- **DAG generator:** edit
  [`dag_config.json`](tools/dag_generator/dag_config.json), then run the
  following from the generator directory:

  ```text
  python dag_generator.py --output generated_dags
  ```

  It generates Task-Comm files for random or application-structured DAGs.
  The default configuration generates 50,400 DAGs; adjust it before running
  if a smaller dataset is needed. A fixed seed, configuration, generator
  version and Python version are needed to reproduce a batch. Existing files
  with conflicting names are not overwritten.

- **Result analysis:** from the repository root, use
  `python -m tools.analyze_results RESULTS_DIR --output-dir ANALYSIS_DIR`.
  This reads existing non-detailed JSON results and produces grouped metric
  charts and pairwise makespan comparisons. Use `--help` for filtering options.
  Pairing uses DAG filenames; it does not verify that same-named inputs have
  identical contents.

- **SAGA HEFT adapter:** run
  `python -m tools.saga_benchmark.run --help` for its options. It prepares the
  pinned SAGA release `v2.1.0` and writes per-DAG CSV results. This optional
  tool is not a simulator dependency.

## Extending TorchHLSim

### Custom input formats

For alternative inputs, pass `dag_file_pattern` and `dag_parser` to
`torchhlsim.simulate.main` from Python. The parser receives a file path and
returns a `torch_geometric.data.Data` object with `x[N, M]` execution costs,
`edge_index[2, E]`, `edge_attr[E, 1]`, `task_ids`, `task_order`, and
`duplicate_edges`. In `edge_index`, row 0 contains destination task indices
and row 1 contains source task indices. The existing
`torchhlsim.data_utils.parse_task_comm_file` is a reference implementation.
With the preparation pipeline enabled, the parser must be pickleable and return
CPU tensors; use the Python multiprocessing main-entry guard. Set
`--pipeline-workers 0` to use a parser that cannot be pickled.

### Custom scheduling algorithms

To implement a list-scheduling strategy, subclass
`torchhlsim.algorithms.ListSchedulingAlgorithm` and implement `prepare(group)`.
Choose one of two decision interfaces:

- **Separate selection:** implement `select_task` and `select_processor`.
  `select_task` returns a task one-hot tensor `[B, N]` and indices `[B]`;
  `select_processor` returns a processor one-hot tensor `[B, M]`, indices
  `[B]`, and processor-selection costs `[B, M]`.
- **Joint selection:** override `select_assignment` to return the same five
  values together: task one-hot, task indices, processor one-hot, processor
  indices, and processor-selection costs.

Here `B` is the batch size, `N` the task count and `M` the processor count.
Every chosen task must be ready, and each one-hot tensor must agree with its
indices. The scheduler passes the current batch state and a ready-task mask to
task and joint-selection methods; `select_processor` receives the chosen task
and its candidate times. Treat the state as read-only. For the complete state
fields, callback contracts and an end-to-end example, see
[`SIMULATION.md`](SIMULATION.md#algorithm-interface-and-tests).

Algorithms can inherit from a more specialized base when its behavior fits:
`RankedListAlgorithm` provides rank-based task selection, and
`PredictiveListAlgorithm` adds processor selection using a prepared prediction
matrix. For example, HEFT and Lookahead build on ranked selection, while PEFT
and PPTS build on predictive selection. A custom algorithm can instead inherit
directly from `ListSchedulingAlgorithm`.

The scheduler also exposes helpers for implementing scheduling decisions and
lookahead strategies:

| Helper | Behavior |
| --- | --- |
| `torchhlsim.scheduler.candidate_times(state, task_indices=None, scheduled_only=False)` | Returns data-ready times, earliest start times (EST) and earliest finish times (EFT), each shaped `[B, K, M]` for `K` candidate tasks. Omit `task_indices` to evaluate all tasks; otherwise pass device-local `torch.long` indices shaped `[B, K]`. It does not filter out tasks that are not ready, so use the `ready` mask when selecting tasks. Set `scheduled_only=True` for trial scheduling to calculate arrivals from already scheduled predecessors only. |
| `torchhlsim.scheduler.advance_timing_state(state, task, processor, proc_idx, est, eft, active=None)` | Returns a new trial state after assigning one-hot `task` and `processor` tensors. It updates completion times, assignments, scheduled flags and the processor timeline, but not the committed `order`, `start`, `proc` or `step` records. The input state is not modified; `active` can leave selected batch items unchanged. |
| `torchhlsim.algorithms.out_degree(succ_mask)` | Counts each task's successors from a successor mask, excluding padded entries. |

`candidate_times` follows the active processor timeline policy, including
insertion gaps. `advance_timing_state` can therefore be used to construct trial
states without committing a scheduling decision to the output records. Avoid
in-place modifications to tensors in either state.

### Detailed output and execution

Override `detailed_fields(prepared, index, task_ids, order)` to add a
JSON-serializable dictionary of algorithm-specific fields to each DAG's
detailed result. It is called only when detailed output is enabled. Do not use
public result keys such as `makespan` or `trace`; conflicts are rejected. The
ranked base class also supports adding prepared matrices through
`detail_matrix_names`.

`torchhlsim.scheduler.simulate_prepared` runs an algorithm instance on prepared
batch tensors and accepts the selected `policy`. To use a custom class through
the standard `run_simulation` path or the CLI, register its name and class in
`BUILTIN_ALGORITHMS` in `torchhlsim.simulate`. The timeline policies and common
metrics are provided by the shared simulator; custom algorithm hooks control
the scheduling decisions and optional algorithm-specific detailed fields.

## Tests

From the repository root:

```text
python -m unittest discover -s tests -t .
```

Some filesystem tests may be skipped when the operating system does not allow
creating symbolic links.

GitHub Actions also runs the core tests on Ubuntu with CPU-only PyTorch;
CUDA-specific tests are skipped.

## Citation and license

This project is released under the MIT License; see [`LICENSE`](LICENSE).
Publication and citation details will be added when available.
