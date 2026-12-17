"""Generate weighted, heterogeneous DAGs in Task-Comm text format."""

import argparse
import hashlib
import itertools
import json
import math
import random
import secrets
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Optional, Sequence, TextIO

import workflows


@dataclass(frozen=True)
class Graph:
    costs: tuple[tuple[int, ...], ...]
    edges: tuple[tuple[int, int, int], ...]
    levels: tuple[tuple[int, ...], ...]
    average_cost_parameter: Optional[int]

    @property
    def computation_sum(self) -> Fraction:
        return Fraction(sum(sum(row) for row in self.costs), len(self.costs[0]))

    @property
    def actual_ccr(self) -> Fraction:
        return Fraction(sum(cost for _, _, cost in self.edges), 1) / self.computation_sum


def validate_parameters(
    *,
    tasks: int,
    processors: int,
    fat: float,
    density: float,
    regular: float,
    jump: int,
    beta: float,
    ccr: float,
    average_cost: Optional[int],
) -> None:
    if tasks < 2:
        raise ValueError("tasks must be at least 2: CCR needs at least one edge")
    if processors < 1:
        raise ValueError("processors must be at least 1")
    if not math.isfinite(fat) or fat <= 0:
        raise ValueError("fat must be finite and positive")
    if not math.isfinite(density) or not 0 <= density <= 1:
        raise ValueError("density must be between 0 and 1")
    if not math.isfinite(regular) or not 0 <= regular <= 1:
        raise ValueError("regular must be between 0 and 1")
    if jump < 1:
        raise ValueError("jump must be at least 1")
    if not math.isfinite(beta) or not 0 <= beta <= 2:
        raise ValueError("beta must be between 0 and 2")
    if not math.isfinite(ccr) or ccr < 0:
        raise ValueError("ccr must be finite and nonnegative")
    if average_cost is not None and average_cost < 1:
        raise ValueError("average_cost must be at least 1")


def generate(
    *,
    tasks: int,
    processors: int,
    fat: float = 0.5,
    density: float = 0.5,
    regular: float = 0.9,
    jump: int = 1,
    beta: float = 1.0,
    ccr: float = 1.0,
    seed: int,
    average_cost: Optional[int] = 50,
) -> Graph:
    """Generate one graph; task IDs start at 1 and follow topological order."""
    validate_parameters(tasks=tasks, processors=processors, fat=fat, density=density,
                        regular=regular, jump=jump, beta=beta, ccr=ccr,
                        average_cost=average_cost)
    rng = random.Random(seed)
    if average_cost is None:
        average_cost = rng.randint(3, 10)

    root = math.sqrt(tasks)
    ideal_width = tasks if fat >= root else max(1, math.floor(fat * root))
    levels: list[list[int]] = []
    remaining = tasks
    next_id = 1
    while remaining:
        width = max(1, int(ideal_width * rng.uniform(regular, 2 - regular)))
        width = min(width, remaining)
        levels.append(list(range(next_id, next_id + width)))
        next_id += width
        remaining -= width

    edge_pairs: list[tuple[int, int]] = []
    for level_index in range(1, len(levels)):
        previous_width = len(levels[level_index - 1])
        for child in levels[level_index]:
            parent_count = min(1 + int(rng.random() * density * previous_width), previous_width)
            parents: set[int] = set()
            for _ in range(parent_count):
                parent_level = rng.randint(max(0, level_index - jump), level_index - 1)
                available = [node for node in levels[parent_level] if node not in parents]
                if available:
                    parents.add(rng.choice(available))
            edge_pairs.extend((parent, child) for parent in sorted(parents))

    costs = []
    for _ in range(tasks):
        task_average = rng.randint(0, 2 * average_cost)
        costs.append(processor_costs(rng, task_average, beta, processors))
    edges = communication_costs(edge_pairs, costs, rng, ccr, 2 * average_cost)
    return Graph(tuple(costs), edges, tuple(tuple(level) for level in levels), average_cost)


def processor_costs(rng: random.Random, center: int, beta: float, processors: int):
    low = center * (1 - beta / 2)
    high = center * (1 + beta / 2)
    return tuple(max(1, round(rng.uniform(low, high))) for _ in range(processors))


def communication_costs(edge_pairs, costs, rng: random.Random, ccr: float, max_weight: int):
    processors = len(costs[0])
    computation_sum = Fraction(sum(sum(row) for row in costs), processors)

    # Allocate an integer communication total by largest remainder.
    communication_total = round(Fraction(str(ccr)) * computation_sum)
    if not edge_pairs and ccr > 0:
        raise ValueError("generated graph has no edges, so a positive CCR cannot be achieved; adjust fat or seed")
    weights = [rng.randint(1, max_weight) for _ in edge_pairs]
    weight_sum = sum(weights)
    allocations = [divmod(communication_total * weight, weight_sum) for weight in weights]
    remainder = communication_total - sum(value for value, _ in allocations)
    order = sorted(range(len(weights)), key=lambda index: allocations[index][1], reverse=True)
    edge_costs = [value for value, _ in allocations]
    for index in order[:remainder]:
        edge_costs[index] += 1
    return tuple(
        (parent, child, cost)
        for (parent, child), cost in sorted(zip(edge_pairs, edge_costs))
    )


def generate_application(
    *,
    mode: str,
    size: int,
    processors: int,
    beta: float,
    ccr: float,
    seed: int,
    average_cost: Optional[int] = 50,
) -> Graph:
    tasks = workflows.task_count(mode, size)
    validate_parameters(tasks=tasks, processors=processors, fat=0.5, density=0.5,
                        regular=0.9, jump=1, beta=beta, ccr=ccr,
                        average_cost=average_cost)
    rng = random.Random(seed)
    levels, edge_pairs, profiles = workflows.make_topology(mode, size, rng)
    if mode in ("gaussian_elimination", "fft"):
        if average_cost is None:
            average_cost = rng.randint(3, 10)
        if mode == "fft":
            costs = [()] * tasks
            for level in levels:
                center = rng.randint(0, 2 * average_cost)
                row = processor_costs(rng, center, beta, processors)
                for node in level:
                    costs[node - 1] = row
        else:
            costs = [processor_costs(rng, rng.randint(0, 2 * average_cost), beta, processors)
                     for _ in range(tasks)]
        max_weight = 1 if mode == "fft" else 2 * average_cost
    else:
        costs = []
        for profile in profiles:
            mean, variance = workflows.PROFILES[profile]
            while True:
                value = rng.gauss(mean, math.sqrt(variance)) if variance else mean
                center = round(100 * value)
                if center > 0:
                    break
            costs.append(processor_costs(rng, center, beta, processors))
        max_weight = 100
        average_cost = None
    edges = communication_costs(edge_pairs, costs, rng, ccr, max_weight)
    return Graph(tuple(costs), edges, levels, average_cost)


def write_task_comm(graph: Graph, output: TextIO) -> None:
    for task, costs in enumerate(graph.costs, start=1):
        print("task", task, *costs, sep="\t", file=output)
    for parent, child, cost in graph.edges:
        print("comm", parent, child, cost, sep="\t", file=output)


PARAMETER_NAMES = ("tasks", "processors", "fat", "density", "regular", "jump",
                   "beta", "ccr", "average_cost")
APPLICATION_PARAMETER_NAMES = ("size", "processors", "beta", "ccr")


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        config = json.load(file)
    if not isinstance(config, dict):
        raise ValueError("config must be a JSON object")
    if not {"parameters", "graphs_per_combination", "seed"} <= set(config) or \
            set(config) - {"mode", "parameters", "graphs_per_combination", "seed"}:
        raise ValueError("config must contain parameters, graphs_per_combination, seed, and optional mode")
    mode = config.get("mode", "random")
    if not isinstance(mode, str) or mode not in ("random", *workflows.APPLICATIONS):
        raise ValueError(f"unknown mode: {mode!r}")
    names = PARAMETER_NAMES if mode == "random" else APPLICATION_PARAMETER_NAMES
    if mode in ("gaussian_elimination", "fft"):
        names = (*names, "average_cost")
    parameters = config["parameters"]
    if not isinstance(parameters, dict) or set(parameters) != set(names):
        raise ValueError(f"{mode} parameters must contain exactly: {', '.join(names)}")
    for name in names:
        values = parameters[name]
        if not isinstance(values, list) or not values:
            raise ValueError(f"{name} must be a non-empty list")
        for value in values:
            if name == "average_cost" and value is None:
                continue
            if name in ("tasks", "size", "processors", "jump", "average_cost"):
                valid = type(value) is int
            else:
                valid = type(value) in (int, float)
            if not valid:
                raise ValueError(f"invalid value for {name}: {value!r}")
        if len(set(values)) != len(values):
            raise ValueError(f"{name} must not contain duplicate values")
    count = config["graphs_per_combination"]
    if type(count) is not int or count < 1:
        raise ValueError("graphs_per_combination must be a positive integer")
    seed = config["seed"]
    if seed is not None and type(seed) is not int:
        raise ValueError("seed must be an integer or null")

    sample = {name: parameters[name][0] for name in names}
    for name in names:
        for value in parameters[name]:
            values = {**sample, name: value}
            if mode == "random":
                validate_parameters(**values)
            else:
                tasks = workflows.task_count(mode, values["size"])
                validate_parameters(tasks=tasks, processors=values["processors"], fat=0.5,
                                    density=0.5, regular=0.9, jump=1, beta=values["beta"],
                                    ccr=values["ccr"], average_cost=values.get("average_cost"))
    return config


def batch_items(parameters: dict, repeats: int, mode: str = "random"):
    names = PARAMETER_NAMES if mode == "random" else APPLICATION_PARAMETER_NAMES
    if mode in ("gaussian_elimination", "fft"):
        names = (*names, "average_cost")
    for values in itertools.product(*(parameters[name] for name in names)):
        graph_parameters = dict(zip(names, values))
        if mode == "random":
            parts = [str(graph_parameters[name]) for name in
                     ("tasks", "ccr", "beta", "jump", "regular", "fat", "density", "processors")]
        else:
            parts = [str(workflows.task_count(mode, graph_parameters["size"])), mode]
            parts.extend(str(graph_parameters[name]) for name in ("size", "ccr", "beta", "processors"))
        if "average_cost" in parameters and len(parameters["average_cost"]) > 1:
            average_cost = graph_parameters["average_cost"]
            parts.append(f"avg{average_cost}" if average_cost is not None else "avgrandom")
        for repeat in range(1, repeats + 1):
            suffix = f"_{repeat}" if repeats > 1 else ""
            yield f"dag_{'_'.join(parts)}{suffix}.ini", graph_parameters


def generate_batch(config: dict, output: Path, display_path: Optional[str] = None) -> None:
    label = str(output) if display_path is None else display_path
    mode = config.get("mode", "random")
    parameters = config["parameters"]
    total = math.prod(len(values) for values in parameters.values()) * config["graphs_per_combination"]
    seed = config["seed"] if config["seed"] is not None else secrets.randbits(64)
    rng = random.Random(seed)
    output.mkdir(parents=True, exist_ok=True)
    for name, _ in batch_items(parameters, config["graphs_per_combination"], mode):
        path = output / name
        if path.exists():
            raise FileExistsError(f"output file already exists: {Path(label) / name}")

    generator_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    workflow_sha256 = hashlib.sha256(Path(workflows.__file__).read_bytes()).hexdigest()
    completed = 0
    for name, graph_parameters in batch_items(parameters, config["graphs_per_combination"], mode):
        graph_seed = rng.getrandbits(64)
        try:
            if mode == "random":
                graph = generate(**graph_parameters, seed=graph_seed)
            else:
                graph = generate_application(mode=mode, **graph_parameters, seed=graph_seed)
            metadata = {
                "mode": mode,
                "parameters": graph_parameters,
                "graph_seed": graph_seed,
                "batch_seed": seed,
                "average_cost_parameter": graph.average_cost_parameter,
                "edges": len(graph.edges),
                "ccr_actual": float(graph.actual_ccr),
                "python_version": sys.version.splitlines()[0],
                "generator_sha256": generator_sha256,
                "workflows_sha256": workflow_sha256,
            }
            with (output / name).open("x", encoding="utf-8", newline="\n") as file:
                for key, value in metadata.items():
                    print(f"// {key}: {json.dumps(value, allow_nan=False)}", file=file)
                write_task_comm(graph, file)
        except (ValueError, OSError) as exc:
            raise type(exc)(f"{name}, seed={graph_seed}, parameters={graph_parameters}: {exc}") from exc
        completed += 1
        if completed % 1000 == 0:
            print(f"Generated {completed}/{total} DAGs", file=sys.stderr, flush=True)
    print(f"Generated {completed}/{total} DAGs in {label}; batch seed={seed}", file=sys.stderr)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="directory for generated DAGs")
    args = parser.parse_args(argv)
    try:
        config = load_config(Path(__file__).resolve().with_name("dag_config.json"))
        generate_batch(config, args.output)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{parser.prog}: error: {exc}\nPartial output, if any, remains in {args.output}.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
