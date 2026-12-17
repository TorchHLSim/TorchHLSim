# DagGenerator

A standalone DAG generator for heterogeneous scheduling. It generates random graphs and application-structure
graphs and writes them in the Task-Comm format. It depends only on the Python 3.10+ standard library.

## Batch generation

Edit `dag_config.json` in the script's directory first, then specify the output directory:

```powershell
python dag_generator.py --output dags
```

Each entry of `parameters` in the configuration is a non-empty list, and the program generates every combination
of these lists; `graphs_per_combination` is the number of graphs generated per combination. For example, with
`tasks` set to `[10, 20]`, `ccr` set to `[0.5, 1]`, a single value for every other parameter and 3 repetitions,
12 graphs are generated in total. Every random graph is generated independently, with its own random topology and
costs; the topology is not fixed. `average_cost` defaults to `[50]`; with `[null]`, each graph picks a random
value from 3–10. Lists must not contain duplicate values. The default random-graph configuration produces
50,400 graphs.

When `mode` is `random` (or omitted), the random-graph parameters above are used. The five configuration
templates for application-structure graphs are in the `configs` directory; to use one, copy its content into
`dag_config.json`. Save the existing configuration first if you want to keep it. The templates define the
complete parameter sets for their respective modes. The FFT template uses 4, 8, 16 and 32 input points. The
Gaussian elimination and FFT templates each generate 2,800 graphs, and the other three templates generate 3,500
graphs each.

The application modes are `gaussian_elimination`, `fft`, `montage`, `cybershake` and `ligo`. The meaning of
`size` depends on the application, as described below. Application graphs do not use the random-topology
parameters `fat`, `density`, `regular` and `jump`. `average_cost` is used only by `gaussian_elimination` and
`fft`; it must be removed from `parameters` for the other three modes. The number of processors, `beta`, `ccr`,
the number of repetitions and the seed mean the same as for random graphs.

An integer `seed` makes the whole batch reproducible; with `null`, a random batch seed is generated. The output
directory may already exist, but it must not contain any file with the same name as one this batch is about to
write, because the program does not overwrite them:

- `dag_<tasks>_<CCR>_<beta>_<jump>_<regular>_<fat>_<density>_<processors>.ini`: a DAG in the Task-Comm format.
  When `average_cost` has several candidate values,
  `_avg<value>` or `_avgrandom` is appended; when several graphs are generated per combination, a sequence number
  such as `_1` or `_2` is appended. The `.ini` extension and the position of the number of tasks are compatible
  with the simulator and the result analyzer.
- Application graphs are named `dag_<actual tasks>_<mode>_<size>_<CCR>_<beta>_<processors>.ini`, with the same
  suffix rules otherwise.

Only DAG files are generated in the output directory. The `//` comments at the start of each graph record its
parameters, the graph seed and batch seed, the actual cost scale (where applicable), the number of edges, the
actual CCR, the Python version and the SHA-256 of the two source files. Using the same generator source, Python
version, configuration and batch seed reproduces the whole batch; a single graph can be regenerated through the
Python interface with the parameters and graph seed in its comments. Keep your batch configuration to reproduce a
whole batch.
If an error occurs during generation, the program reports it and keeps the files already written; check and deal
with the incomplete batch before running again, because existing files are never skipped or overwritten
automatically.
The single-graph Python interface `generate`, `generate_application` and `write_task_comm` is also available.

## Task-Comm format

Task IDs start at 1 and follow a topological order. Tasks are written first, then edges, with fields separated by
tabs:

```text
task    1    cost on processor 1    cost on processor 2
comm    source task ID    destination task ID    communication cost
```

Batch output starts with `//` comments, followed by numeric tasks and edges, without virtual nodes. All costs are
non-negative integers; a real task costs at least 1 on every processor, and a communication cost may be 0 (a
zero-cost edge is still a dependency). The number of processors is determined by the number of cost fields in each
`task` line.

## Random graph model and limitations

This is a generation method that **follows the paper and
[DAGGEN](https://github.com/frs69wq/daggen)**; it is not an exact reproduction of the original PEFT
generator. The parameters and their implementation are as follows:

- `tasks >= 2`, `processors >= 1`; `fat > 0` controls the layer width and defaults to 0.5. Following PEFT, the
  ideal layer width is `max(1, floor(fat * sqrt(tasks)))` (at most the number of tasks), not the original
  DAGGEN's `floor(tasks ** fat)`.
- Following DAGGEN's `regular`, each layer's width is sampled uniformly from `[regular, 2 - regular]` times the
  ideal width and rounded down, with a minimum of 1; the last layer is truncated to the remaining number of
  tasks. The default is 0.9 and the valid range is 0–1; the actual mean layer width is affected by rounding and by
  the truncation of the last layer.
- Parent-child relations follow DAGGEN's `density` and `jump`, which default to 0.5 and 1. For every task outside
  the first layer, `min(1 + floor(U * density * number of tasks in the previous layer), number of tasks in the
  previous layer)` parent candidate attempts are drawn, where `U` is uniform on `[0, 1)`. Each attempt picks a
  layer at most `jump` layers back at random, then picks a parent at random among the tasks in it that have not
  been chosen yet; if that layer has no task left to choose, the attempt is dropped. The valid range of `density`
  is 0–1, and `jump >= 1`. Every task outside the first layer has at least one parent; the graph may have several
  entries, several exits and even several weakly connected components. No virtual nodes are added and there is no
  out-degree limit.
- `average_cost` is the sampled cost scale of the graph, defaulting to 50; it is not the actual mean after
  generation. When `null` is given explicitly, each graph picks a random value from 3–10. The cost center of each
  task is drawn as an integer uniformly from `[0, 2 * average-cost]`; the cost on each processor is drawn
  uniformly from the center multiplied by `[1 - beta/2, 1 + beta/2]` and rounded with Python's `round`, then
  **raised to at least 1** (a cost that rounds to 0 becomes 1, following
  [sharma-n/DAG_Scheduling](https://github.com/sharma-n/DAG_Scheduling), and this also
  keeps the minimum critical-path cost from being 0, which would leave SLR undefined). A task with center 0
  therefore costs 1 on every processor. This lower bound makes the actual cost distribution slightly higher than
  the formula above, more noticeably when `average_cost` is small or `beta` is large. `beta` is limited to 0–2,
  and no additional 10% lower bound is imposed. After generation, the actual mean cost of a task need not equal
  its center.
- `ccr` is defined as the sum of communication edge costs divided by the sum over tasks of the mean execution
  cost across processors. The denominator is computed from the **output integer execution costs**; the total
  communication cost is the nearest integer to the target CCR times the denominator, and is then distributed over
  the edges by random positive integer weights using the largest-remainder method. The actual CCR is therefore
  usually only an approximation of the target, with an error of at most 0.5 in the total communication cost. To
  preserve the CCR, **each edge is not forced to cost at least 1**, so a small CCR may produce zero-cost
  communication edges.

If all tasks fall in the same layer, the graph has no edges; a positive CCR cannot be achieved then, and the
program reports an error.

## Scientific-workflow graphs

The generator includes synthetic graph patterns for Gaussian elimination, FFT, Montage, CyberShake and LIGO.
Each pattern uses an application-specific `size` parameter. As with random DAGs, the graph costs can be configured
with `processors`, `beta` and `ccr`, and the random seed controls reproducibility. The topology parameters
`fat`, `density`, `regular` and `jump` apply only to random DAGs. `average_cost` applies only to Gaussian
elimination and FFT. These graphs model application structures; they are not records of actual application runs.
The Gaussian-elimination and FFT structures follow the HEFT paper (Topcuoglu et al., 2002, Section 5.3,
Figures 8 and 10); the PEFT paper also describes the task counts for these two graph types.

- `gaussian_elimination`: `size` is the matrix order m, at least 2; the number of tasks is `(m-1)(m+2)/2`.
- `fft`: `size` is the number of input points m, which must be a power of 2 and at least 2. The graph contains
  `2m-1` recursive-call tasks and `m*log2(m)` butterfly tasks; the recursive-call tree is complete.
- `montage`: `size` is the number of input images n, at least 2; each pair of images produces one mDiffFit, and
  the number of tasks is `6+2n+n(n-1)/2`.
- `cybershake`: `size` is the number of branches n, at least 1, and the number of tasks is `2n+4`; each branch
  randomly picks one of the two ExtractSGT tasks.
- `ligo`: `size` is the number of branches n, at least 1, and the number of tasks is `4n+4`; each branch randomly
  picks one of the two Thinca groups. The last two modes are therefore random in branch selection.

The task costs of Gaussian elimination are sampled with the same `average_cost` and `beta` method as for random
graphs. FFT uses the same cost scale too, but follows HEFT's description that tasks in the same layer have equal
costs: one set of processor costs is drawn per layer and shared by all tasks in that layer. All FFT edges get the
same communication allocation weight, so after rounding to integers the edge costs differ by at most 1; this is
a discrete approximation of the paper's equal edge weights within a layer, and it does not claim that edge
weights are drawn separately for each layer.

The task-type costs of Montage, CyberShake and LIGO follow the actual execution profiles in Tables 1, 2 and 4 of
Bharathi et al., *Characterization of Scientific Workflows* (2008). The base time of each task type is sampled
from a normal distribution with the table's Mean(s) as its mean and `sqrt(Variance)` as its standard deviation;
only values that are greater than 0 after multiplying by 100 and rounding are accepted (zero variance takes the
table mean directly). The integer scale of 100 and the truncation boundary are this generator's own choices; the
normal distribution follows Section 5 of the paper, and this does not mean the paper's model linking input size
and runtime is fully reproduced. Each processor's cost is then sampled uniformly from
`[base cost*(1-beta/2), base cost*(1+beta/2)]` and rounded, again with a minimum of 1. In the table below, the
mean and variance are in seconds and seconds squared:

| Mode | Task type: mean / variance |
|---|---|
| Montage | mProject 13.59/0.06, mDiffFit 10.59/0.01, mConcatFit 13.60/0, mBgModel 10.88/0, mBackground 10.74/0.03, mImgtbl 10.69/0, mAdd 30.34/0, mShrink 12.26/0, mJPEG 10.96/0 |
| CyberShake | ExtractSGT 355.31/180000, Seismogram Synthesis 63.35/438, ZipSeismograms 942.37/0, PeakValCalc Okaya 1.36/3.91, ZipPeakSA 398.79/0 |
| LIGO | TmpltBank 18.14/0.18, Inspiral 460.21/297000, Thinca 5.37/0.06, TrigBank 5.11/0 |

Application graphs and random graphs share the same CCR definition and integer-total normalization. Except for
FFT, each edge of an application graph first gets an independently drawn integer from 1–100 as its communication
allocation weight, and the target total is then distributed by the largest-remainder method; this edge-weight
distribution is this project's choice, not the paper's file-size model.

## Tests

```powershell
python -m unittest discover -s tests -v
```
