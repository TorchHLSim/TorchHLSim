# Simulation and Algorithm-Extension Guide

The simulator schedules DAGs in batches with PyTorch and supports HEFT, Lookahead, PEFT, PPTS, IPPTS and CPOP.
It requires PyTorch and PyTorch Geometric; GPU runs also need a CUDA-enabled PyTorch build.

## Code layout

The simulator core lives in `torchhlsim/` and can be imported directly from the repository root, for example
`from torchhlsim.algorithms import HEFTAlgorithm`; the project does not need to be installed.
The command-line entry point remains `simulate.py` in the repository root. Code that used to import root-level
modules such as `algorithms` or `scheduler` must now use the package paths `torchhlsim.algorithms`,
`torchhlsim.scheduler` and so on.
Core simulator tests are in `tests/`; Python tests for individual examples and tools are kept with those
components. Run the core test suite from the repository root with:

```powershell
python -m unittest discover -s tests -t .
```

## DAG generator

The repository includes an optional [DAG generator](tools/dag_generator/README.md) in `tools/dag_generator/`.
Its Task-Comm output can be used directly as simulator input. The generator's configuration and full usage are
described in its README; running the simulator does not depend on it.

## Optional SAGA comparison

The [SAGA HEFT comparison tool](tools/saga_benchmark/README.md) runs an exploratory benchmark in a separate
environment with a pinned SAGA version. It is not a runtime dependency of the simulator. Model adaptation and
timing differences are described in the tool's README.

## Running

The algorithm must be chosen with `--algorithm`. The default input directory `dags/` contains one example DAG.
The following examples use insertion scheduling:

```powershell
python .\simulate.py --dag-dir .\dags --algorithm heft --policy insertion --device cpu --detailed
python .\simulate.py --dag-dir .\dags --algorithm lookahead --policy insertion --device cpu --detailed
python .\simulate.py --dag-dir .\dags --algorithm peft --policy insertion --device cpu --detailed
python .\simulate.py --dag-dir .\dags --algorithm ppts --policy insertion --device cpu --detailed
python .\simulate.py --dag-dir .\dags --algorithm ippts --policy insertion --device cpu --detailed
python .\simulate.py --dag-dir .\dags --algorithm cpop --policy insertion --device cpu --detailed
```

`--dag-dir` points to a directory containing `.ini` files. `--device` accepts `auto`, `cpu`, `cuda` and other
PyTorch devices, and `--batch-size` is the batch size for DAGs of the same shape. `--policy` supports
`append-only` (the default, which appends tasks at the end of a processor's queue) and `insertion` (which places a
task in the earliest available gap). Use the same policy when comparing results.

Results are written to `simulation_results/results.json` by default. The output directory is created if it does
not exist, and `--output` selects another path. Running again overwrites an existing output file. The program
refuses to let the output overwrite an input DAG; the path check does not resolve the real path of each ordinary
input file.
While running, the program prints stage progress and elapsed time in whole seconds. The batch-simulation stage
covers algorithm preparation, scheduling, metrics and result assembly, so it is not a pure scheduling time.
The device is synchronized at the end of CUDA computation stages. The total runtime runs from the start of the
script until the main results are written and flushed. It includes imports and the work between stages, but not
interpreter startup, closing the output file or the final terminal output.

### Data preparation pipeline

By default, reading, parsing, validation, topological sorting and CPU tensor preparation run in multiple
processes. The main process moves the prepared batches to the selected device and performs scheduling, metric
computation and result assembly. For example:

```powershell
python .\simulate.py --dag-dir .\dags --algorithm heft --policy insertion --device cuda --batch-size 1024 --pipeline-workers 4 --output .\simulation_results\heft_pipeline.json
```

`--pipeline-workers` defaults to 4. Setting it to 0 disables the pipeline and prepares all DAGs in the main
process; negative values are invalid. The command line does not accept abbreviated option names. Each preparation
worker sets PyTorch's CPU thread count to one; the main process's thread count and operating-system thread
priority are unchanged. Prefetching in the process pool is bounded, and the
main process's pending buffer is limited: when the buffer reaches about 512 MiB or `8 * batch-size` graphs, a
partially filled batch is processed early. These limits do not cover in-flight process tasks, temporary
simulation tensors or output results, so they must not be treated as a total memory limit.
DAGs are still grouped strictly by the number of tasks and processors after virtual nodes are added, and shapes
are never mixed. `--batch-size` is an upper bound, so actual batches may be smaller. Simulation can start
without waiting for all DAGs to be prepared, so later preparation can overlap with the simulation of the current
batch. At the end of the run, the program prints the number of batches and batch-size statistics.
No result file is written if the input is invalid or a worker process fails.

Reading, preparation and simulation overlap in the pipeline, so the log reports the elapsed time of the whole
pipeline, which cannot be compared with the sum of per-process times. The total runtime covers the same scope as
in non-pipeline mode. Process startup, data transfer and the actual batch sizes all affect performance, and the
pipeline is not guaranteed to be faster on every dataset and device.
When using the pipeline through the Python interface, a custom parser must be serializable with `pickle` and
return CPU tensors, and the calling entry point must follow the multiprocessing `if __name__ == "__main__":`
convention. Input files must have unique names, even if they are in different subdirectories. Non-pipeline mode
has none of these restrictions.

## Input and metrics

The input uses the Task-Comm text format: `task <task ID> <execution cost on each processor>` and
`comm <source task ID> <destination task ID> <communication cost>`. Whole-line comments starting with `//` are
ignored. Duplicate edges with the same endpoints and the same communication cost are merged with a warning;
duplicate edges with different costs raise an error. When a DAG has several entry or exit tasks, zero-cost
virtual nodes are added automatically without modifying the source file; virtual nodes take part in scheduling
and in the slack average.
Invalid DAGs, cycles, duplicate task IDs, negative or non-finite costs and non-positive critical paths raise
errors.

From the command line, the simulator reads `*.ini` Task-Comm files in the directory by default. To use another
DAG format, pass `file_pattern`/`dag_file_pattern` and `dag_parser` to `data_utils.load_dag_samples` or
`simulate.main` through the Python interface. The parser receives a file path, parses the required format
directly and returns `torch_geometric.data.Data`: `x[N, M]` is the execution-cost matrix; `edge_index[0]` holds
destination task indices and `edge_index[1]` source task indices, and `edge_attr[E, 1]` holds communication
costs; `task_ids` is arranged in the row order of `x`, `task_order` holds the row indices in the original task
order, and `duplicate_edges` is the number of merged duplicate edges.
The default `parse_task_comm_file` reads a Task-Comm file and delegates its content to `parse_task_comm_text`.
A custom `dag_parser` can parse other formats directly; the repository does not include parsers for other formats.

For each DAG, the results contain makespan, `critical_path_min_cost` (CP_MIN), SLR, speedup and slack. The top
level contains the mean makespan, mean SLR, mean speedup and mean slack together with the algorithm, policy and
device; it does not contain mean CP_MIN. CP_MIN is computed by
first selecting the longest entry-to-exit path by mean task execution cost and communication cost, then summing
the minimum execution costs of the tasks on that path; among paths of equal length, the first one in the order of
input tasks and communication edges is used. SLR is makespan divided by CP_MIN.
Speedup is the minimum total single-processor execution cost divided by makespan. Slack is the average, over
tasks, of `makespan - tlevel - blevel`. Here, `tlevel` is the longest dependency-path cost from an entry to just
before the task, and `blevel` is the longest dependency-path cost from the task through an exit. Task execution
costs use the processors actually assigned; communication costs apply only to edges whose tasks are assigned to
different processors. These path lengths use DAG dependencies only; no edges are added for processor queue order.

## Detailed output

`--detailed` additionally outputs the task order, the processor and the start and end times of each task, plus,
for each step, the ready tasks, data-ready times, per-processor EST and EFT, and `processor_cost`. Processors are
numbered from 0, task IDs keep the input IDs, and virtual task IDs are generated in the order they are added.
The row order of the matrices matches `tasks`. Data-ready times do not include processor idle time; with
insertion, EST is the earliest gap after data arrival that can hold the task.

- HEFT outputs the upward `rank`; the processor score is EFT.
- Lookahead uses HEFT's `rank`. Following Algorithm 1 of the original paper, it tentatively schedules the current
  task on each candidate processor and, in each temporary state, schedules its direct successors with HEFT. The
  processor score is the maximum EFT of those successors, or the task's own EFT when it has no successors.
  Unscheduled predecessors of the successors are ignored during tentative scheduling. Successors are tried in
  descending rank; ties are broken by satisfying dependencies among the successors first and then by task index.
  Ties in the processor score select the processor with the smallest index. Only the final scheduling is written
  to the results and the trace.
- PEFT outputs `oct` and PPTS outputs `pcm`. Each priority is the row mean of the
  corresponding priority matrix, and the processor scores are EFT plus OCT and PCM, respectively.
- IPPTS outputs `pcm`. The priority is the row mean of PCM multiplied by the deduplicated out-degree, and the
  processor score is `EFT + PCM - the task's execution cost on the candidate processor`.
- CPOP outputs `rank_u`, `rank_d`, `rank`, `critical_path` and `critical_processor`. Tasks on the path are
  assigned to that processor, and the others are placed by EFT.
  Following the paper, the path starts at the entry task and follows successors whose priority equals the
  entry's priority; ties are broken by taking the first one in input communication-edge order. The bidirectional
  ranks use float64, and equality is judged with a tolerance that scales with the number of tasks and the path
  length. This rule may select a path that is not strictly the longest. It is used only for CPOP scheduling and
  does not affect any algorithm's CP_MIN.

## Paper result statistics

`tools/analyze_results.py` is a standalone post-processing script. It only reads existing simulation JSON files,
does not run experiments and needs no extra dependencies. It reads the number of tasks from file names that follow
the `dag_<number of tasks>_...ini` pattern; for other names, it reads the corresponding `.ini` file through
`dag_dir` in the JSON and counts the `task` lines. `--dag-dir` can also specify the input directory. Pairwise
comparisons are matched by DAG file name; the contents of files with the same name are not checked.

Put the non-detailed result JSON files of all algorithms for the same policy and device in one directory, and
replace the paths below with the actual ones:

```powershell
python .\tools\analyze_results.py .\path\to\results --output-dir .\path\to\analysis --scheduler insertion --device cuda --dag-dir .\path\to\dags
```

The script sorts the JSON files by name, uses the first non-detailed result as the baseline, and computes means
and pairwise makespan comparisons over the DAG files common to all results. If the directory contains several
policies, devices or several results for one algorithm, use the filter options or arrange them into a single
experiment set. The output consists of three grouped SVG bar charts (mean SLR, speedup and slack by number of
tasks), `metrics_by_number_of_tasks.csv` and `pobs_makespan.csv`. Each row of the POBS CSV gives the number and
percentage of better, worse and equal cases of the first algorithm relative to the `compared_with` algorithm; a
makespan difference of at most `1e-6` counts as equal.
`--algorithm-order heft cpop lookahead peft ppts ippts` sets the algorithm order in the charts and CSV files;
algorithms that are not listed are appended in the default order.

## Algorithm interface and tests

The current extension interface is mainly meant for adding list-scheduling decision strategies while keeping the
existing DAG, execution/communication cost and time-advance model. It is not a plugin system that supports
arbitrary system models without changing the core code. Typical places to make changes:

- Input and batch data preparation: modify `torchhlsim/data_utils.py`, or compute the data an algorithm needs in
  its `prepare(group)`.
- Task and processor decisions: implement `select_task` and `select_processor` in the algorithm class, or
  implement `select_assignment` for joint selection.
- Time computation and state advancement: if a new method changes the semantics of EST/EFT, communication or
  processor timelines, modify the shared implementation in `torchhlsim/scheduler.py`.
- Metrics and result output: the summary provides the common scheduling metrics; detailed output contains the
  common scheduling records and trace, plus algorithm-specific fields provided through `detailed_fields`. Adding a
  common metric still requires updating result assembly and the documentation.

An extension algorithm can subclass `algorithms.ListSchedulingAlgorithm`, implement the batched `prepare`, and
choose one of the following decision styles:

- Stepwise selection: implement `select_task` and `select_processor`. The former returns the task one-hot
  `[B, N]` and the indices `[B]`; the latter returns the processor one-hot `[B, M]`, the indices `[B]` and the
  algorithm's selection cost for each processor `[B, M]`, which appears as `processor_cost` in the detailed trace.
  All existing algorithms use this style.
- Joint selection: override `select_assignment(prepared, ready, state, scale)` and return the task one-hot, the
  task indices, the processor one-hot, the processor indices and the processor selection costs for the selected
  tasks; the last value is the algorithm's selection cost for each processor `[B, M]`. The tensor shapes are the
  same as in stepwise selection. `select_task` and `select_processor` need not be implemented.

To add algorithm-specific detailed output, override `detailed_fields(prepared, index, task_ids, order)` and
return a dictionary of JSON-serializable fields for one DAG. `index` is the index within the current batch,
`task_ids` is arranged by task index, and `order` holds task indices in scheduling order. The method is called
only for detailed output and must not overwrite common fields; by default it outputs `rank` from `prepared` if
present. Rank-based algorithms with static prediction matrices can list the matrix fields to output in
`detail_matrix_names`.

`scheduler.simulate_prepared` is responsible for the ready state, timelines, insertion and the scheduling result;
in each round, it selects one ready task and one processor per graph. `ready` has shape `[B, N]`; an extension
algorithm must exclude tasks that are not ready and make sure the returned one-hot tensors are consistent with the
indices. `scale` is the mean execution cost of each graph, `w.mean(dim=(1, 2)).clamp_min(1e-6)`, of shape `[B]`.
It can be used to normalize an algorithm's priorities or processor selection costs so that scores do not change
in scale when all execution costs of a graph change together.

When `select_assignment` and `select_task` are called, `state` contains the following batched state:

| Field | Shape | Meaning |
| --- | --- | --- |
| `w` | `[B, N, M]` | Execution cost of each task on each processor |
| `adj`, `comm` | `[B, N, N]` | DAG adjacency mask and communication costs |
| `scheduled` | `[B, N]` | Mask of scheduled tasks |
| `aft`, `start`, `proc` | `[B, N]` | Finish time, start time and processor index; entries are valid only for tasks whose `scheduled` is true |
| `assign` | `[B, N, M]` | One-hot processor assignment of scheduled tasks |
| `order` | `[B, N]` | Scheduling order; the first `step` entries are committed and the rest are not yet valid |
| `step` | integer | Current scheduling step |
| `avail` | `[B, M]` | Available time of each processor under the append-only policy |
| `block_start`, `block_end`, `block_valid` | `[B, M, K]` | Processor time blocks and validity mask under the insertion policy; provided only for that policy |

In the subsequent call to `select_processor`, the state also contains `task_idx` `[B]`, `data_ready` `[B, M]` and
`duration` `[B, M]`: the index of the selected task, and its data-ready time and execution cost on each
processor. Extension callbacks should treat `state` as read-only input; to try out a placement and advance the
time state, use `scheduler.advance_timing_state`. The `_adj_f` field is internal to the scheduler, is not part of
the extension interface, and extension algorithms should not depend on it. `algorithms.out_degree` counts real
successors on demand and ignores padding.

Joint selection can call `scheduler.candidate_times(state, task_indices=None)` to obtain the data-ready time, EST
and EFT of candidate tasks on demand; the three returned tensors all have shape `[B, K, M]`. `task_indices` is a
`torch.long` index tensor `[B, K]` on the current device; if omitted, all tasks are computed in task-index order.
The function does not filter ready tasks, so during normal scheduling the caller must apply the `ready` mask.
To try out tasks that are not ready, pass `scheduled_only=True`, which considers only the predecessors already
scheduled in the state. It uses the same data-arrival and insertion rules as the scheduler's stepwise selection,
and nothing is computed for all candidates unless it is called. Computing all candidates can take a lot of GPU
memory, so an extension algorithm can pass task indices in chunks.

`scheduler.advance_timing_state` builds the next timing state from a selected task, processor, EST and EFT. The
`task` and `processor` arguments are one-hot tensors, and `proc_idx` is the processor index. The function does
not modify the input state; an optional `active` mask keeps samples without a task in the batch unscheduled.
It updates AFT, the assignment, the scheduled mask and the processor timelines, but **does not update** the
`order`, `start`, `proc` or `step` records. An algorithm can use it to build a temporary state and try out a
placement, while the main loop still commits the actual scheduling. Shared graph tensors and fields that are not
updated may share storage with the input and must not be modified in place.

For example, the following demonstrates joint selection of the minimum EFT only; it is **not a complete
implementation of the LEFT method described in the [paper](https://doi.org/10.1007/s10586-025-05576-7)**:

```python
import torch
import torch.nn.functional as F
from torchhlsim.algorithms import ListSchedulingAlgorithm
from torchhlsim.scheduler import candidate_times

class MinEFTPair(ListSchedulingAlgorithm):
    def prepare(self, group):
        return {}

    def select_assignment(self, prepared, ready, state, scale):
        _, _, eft = candidate_times(state)
        batch, tasks, processors = eft.shape
        scores = eft.masked_fill(~ready.unsqueeze(-1), float("inf"))
        best = scores.flatten(1).argmin(dim=1)
        task_idx, proc_idx = best // processors, best % processors
        task = F.one_hot(task_idx, tasks).to(eft.dtype)
        proc = F.one_hot(proc_idx, processors).to(eft.dtype)
        cost = eft[torch.arange(batch, device=eft.device), task_idx]
        return task, task_idx, proc, proc_idx, cost
```

An extension class can be used directly with `simulate_prepared`. To use it through the command-line
`--algorithm` option, it must also be registered in `BUILTIN_ALGORITHMS` in `torchhlsim/simulate.py`.
