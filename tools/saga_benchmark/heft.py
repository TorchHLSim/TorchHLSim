"""SAGA HEFT benchmark on Task-Comm DAGs; this is not an exact model match."""

import argparse
import csv
import logging
import math
import os
import random
import sys
import time
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

from saga import Network, TaskGraph
from saga.schedulers import HeftScheduler
from saga.schedulers.cpop import upward_rank


ZERO_COST_REPLACEMENT = 1e-6


class ExpectedSuperNodeWarnings(logging.Filter):
    def filter(self, record):
        return record.getMessage() not in {
            "Task graph has multiple sources; adding super source.",
            "Task graph has multiple sinks; adding super sink.",
        }


def load_instance(path):
    tasks = []
    dependencies = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            parts = line.split()
            if not parts or parts[0].startswith("//"):
                continue
            if parts[0] == "task":
                tasks.append((parts[1], [float(x) for x in parts[2:]]))
            elif parts[0] == "comm":
                dependencies.append((parts[1], parts[2], float(parts[3])))
            else:
                raise ValueError(f"{path}: unknown record: {parts[0]}")

    if not tasks or not tasks[0][1]:
        raise ValueError(f"{path}: missing tasks or processors")
    processor_count = len(tasks[0][1])
    if any(len(costs) != processor_count for _, costs in tasks):
        raise ValueError(f"{path}: inconsistent processor counts")

    columns = [
        sum(costs[index] for _, costs in tasks) / len(tasks)
        for index in range(processor_count)
    ]
    overall_mean = sum(columns) / processor_count
    if overall_mean <= 0 or any(value <= 0 for value in columns):
        raise ValueError(f"{path}: cannot derive positive processor speeds")
    nodes = [(str(index), overall_mean / value) for index, value in enumerate(columns)]
    edges = [(a[0], b[0], 1.0) for a, b in combinations(nodes, 2)]
    network = Network.create(nodes, edges)
    task_graph = TaskGraph.create(
        [(name, sum(costs) / processor_count) for name, costs in tasks],
        dependencies,
    )
    zero_cost_tasks = 0
    super_nodes = 0
    for task in task_graph.tasks:
        if task.name in ("__super_source__", "__super_sink__"):
            super_nodes += 1
        if task.cost == 0:
            zero_cost_tasks += 1
            task.cost = ZERO_COST_REPLACEMENT
    return network, task_graph, len(tasks), len(dependencies), processor_count, zero_cost_tasks, super_nodes


def validate_schedule(schedule, graph, network):
    tasks = [task for node_tasks in schedule.mapping.values() for task in node_tasks]
    scheduled = {task.name: task for task in tasks}
    if len(tasks) != len(scheduled) or set(scheduled) != {task.name for task in graph.tasks}:
        raise ValueError("schedule does not contain every task exactly once")
    for node_name, tasks in schedule.mapping.items():
        for index, task in enumerate(tasks):
            expected = graph.get_task(task.name).cost / network.get_node(node_name).speed
            if not math.isclose(task.end - task.start, expected, abs_tol=1e-7):
                raise ValueError(f"incorrect duration for task {task.name}")
            if index and tasks[index - 1].end > task.start + 1e-7:
                raise ValueError(f"overlap on processor {node_name}")
    for edge in graph.dependencies:
        parent, child = scheduled[edge.source], scheduled[edge.target]
        transfer = 0.0 if parent.node == child.node else edge.size
        if parent.end + transfer > child.start + 1e-7:
            raise ValueError(f"dependency violation: {edge.source} -> {edge.target}")


def evaluate_instance(index, path):
    start = time.perf_counter()
    network, graph, n, edges, processors, zero_cost_tasks, super_nodes = load_instance(path)
    prepared = time.perf_counter()
    schedule = HeftScheduler().schedule(network, graph)
    finished = time.perf_counter()
    if index < 40:
        validate_schedule(schedule, graph, network)
    makespan = schedule.makespan
    upward_rank.cache_clear()
    return (
        path.name,
        n,
        edges,
        processors,
        prepared - start,
        finished - prepared,
        makespan,
        index < 40,
        zero_cost_tasks,
        super_nodes,
    )


def evaluate(item):
    index, filename = item
    path = Path(filename)
    try:
        return evaluate_instance(index, path)
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        raise RuntimeError(f"Failed on {path}: {exc}") from exc


def init_worker(zero_cost_replacement):
    global ZERO_COST_REPLACEMENT
    ZERO_COST_REPLACEMENT = zero_cost_replacement
    logging.getLogger().addFilter(ExpectedSuperNodeWarnings())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--zero-cost-replacement", type=float, default=1e-6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if not math.isfinite(args.zero_cost_replacement) or args.zero_cost_replacement <= 0:
        parser.error("--zero-cost-replacement must be finite and positive")
    files = sorted(args.dataset.glob("*.ini"))
    if not files:
        raise ValueError(f"No .ini files found in {args.dataset}")
    random.Random(42).shuffle(files)
    if args.limit is not None:
        files = files[: args.limit]
    print(
        f"python={sys.version} workers={args.workers} files={len(files)} "
        f"hashseed={os.environ.get('PYTHONHASHSEED')} "
        f"zero_cost_replacement={args.zero_cost_replacement}",
        flush=True,
    )
    start = time.perf_counter()
    total_prepare = total_schedule = 0.0
    with args.output.open("x", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(
            ["file", "tasks", "edges", "processors", "prepare_s", "schedule_s",
             "makespan", "validated", "zero_cost_replaced", "super_nodes"]
        )
        with Pool(args.workers, initializer=init_worker, initargs=(args.zero_cost_replacement,)) as pool:
            for count, result in enumerate(
                pool.imap_unordered(evaluate, enumerate(map(str, files)), chunksize=1),
                1,
            ):
                writer.writerow(result)
                total_prepare += result[4]
                total_schedule += result[5]
                if count % 1000 == 0 or count == len(files):
                    output.flush()
                    elapsed = time.perf_counter() - start
                    print(
                        f"completed={count}/{len(files)} wall_s={elapsed:.2f} "
                        f"throughput={count / elapsed:.3f}/s "
                        f"prepare_worker_s={total_prepare:.2f} "
                        f"schedule_worker_s={total_schedule:.2f}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
