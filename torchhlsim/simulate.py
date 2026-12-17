"""A list-scheduling simulator for heterogeneous multiprocessor systems based on PyTorch."""
import time

PROGRAM_STARTED_AT = time.perf_counter()

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import stat
import sys

import torch

from .algorithms import (
    CPOPAlgorithm, HEFTAlgorithm, IPPTSAlgorithm, LookaheadAlgorithm, PEFTAlgorithm,
    PPTSAlgorithm,
)
from .data_utils import PROGRESS_INTERVAL, group_dags_by_shape, load_dag_samples, slice_group, validate_samples
from .scheduler import SCHEDULING_POLICIES, critical_path_min_cost, schedule_metrics, simulate_prepared
from .timing_utils import StageTimer


BUILTIN_ALGORITHMS = {
    "heft": HEFTAlgorithm,
    "lookahead": LookaheadAlgorithm,
    "ippts": IPPTSAlgorithm,
    "cpop": CPOPAlgorithm,
    "peft": PEFTAlgorithm,
    "ppts": PPTSAlgorithm,
}


@torch.no_grad()
def run_simulation(
    samples,
    dag_dir,
    device,
    batch_size,
    detailed=False,
    progress_interval=None,
    policy="append-only",
    report_stages=False,
    algorithm="heft",
):
    if policy not in SCHEDULING_POLICIES:
        raise ValueError(f"Unsupported scheduling policy: {policy}")
    if batch_size <= 0:
        raise ValueError("batch size must be greater than 0")
    if progress_interval is not None and progress_interval <= 0:
        raise ValueError("progress interval must be greater than 0")
    if not samples:
        raise ValueError("No DAGs to simulate")
    if algorithm not in BUILTIN_ALGORITHMS:
        raise ValueError(f"Unsupported algorithm: {algorithm}")
    timer = StageTimer("Validate DAGs: read task IDs and check costs") if report_stages else None
    ids_by_name = validate_samples(samples)
    if timer is not None:
        timer.finish()
    timer = StageTimer("Prepare data: group DAGs, sort topologically and build tensors", device) if report_stages else None
    groups = group_dags_by_shape(
        samples, device=device, progress_interval=progress_interval if report_stages else None
    )
    if timer is not None:
        timer.finish()
    timer = StageTimer("Simulate batches: prediction matrices, scheduling, metrics and results", device) if report_stages else None
    result = simulate_groups(
        groups.values(), ids_by_name, len(samples), device, batch_size,
        detailed, progress_interval, policy, algorithm,
    )
    if timer is not None:
        timer.finish()
    return result


def raise_for_invalid(message, names, invalid):
    if not invalid.any():
        return
    bad = [names[i] for i in invalid.nonzero().flatten().tolist()]
    shown = ", ".join(bad[:5]) + (f" and {len(bad) - 5} more" if len(bad) > 5 else "")
    raise ValueError(f"{message}: {shown}")


@torch.no_grad()
def simulate_groups(groups, ids_by_name, total, device, batch_size, detailed, progress_interval, policy, algorithm):
    strategy = BUILTIN_ALGORITHMS[algorithm]()
    results = []
    completed = 0
    next_report = progress_interval
    for group in groups:
        count = len(group["names"])
        for offset in range(0, count, batch_size):
            part = slice_group(group, torch.arange(offset, min(offset + batch_size, count)))
            prepared = strategy.prepare(part)
            invalid = torch.zeros(len(part["names"]), dtype=torch.bool, device=device)
            for value in prepared.values():
                invalid |= ~torch.isfinite(value).reshape(len(invalid), -1).all(dim=1)
            raise_for_invalid("Algorithm preparation produced non-finite values", part["names"], invalid)
            outcome = simulate_prepared(
                part["w_batch"], part["adj_batch"], part["comm_batch"],
                strategy, prepared, record_trace=detailed, policy=policy,
            )
            cp = critical_path_min_cost(
                part["w_batch"], part["succ_idx_batch"], part["succ_mask_batch"],
                part["succ_comm_batch"], part["entry_mask_batch"],
                part["task_order_batch"], part["order_batch"]
            )
            raise_for_invalid("Critical-path cost must be positive and finite", part["names"], ~torch.isfinite(cp) | (cp <= 0))
            raise_for_invalid("Schedule produced non-finite values", part["names"], ~torch.isfinite(outcome["makespan"]))
            raise_for_invalid("Makespan must be positive", part["names"], outcome["makespan"] <= 0)
            speedup, slack = schedule_metrics(
                part["w_batch"], part["adj_batch"], part["comm_batch"],
                outcome["proc"], outcome["makespan"], part["order_batch"],
            )
            raise_for_invalid("Metrics contain non-finite values", part["names"], ~torch.isfinite(speedup) | ~torch.isfinite(slack))
            metric_values = torch.stack((outcome["makespan"], cp, speedup, slack), dim=1).cpu().tolist()
            for i, name in enumerate(part["names"]):
                makespan, critical_path, graph_speedup, graph_slack = metric_values[i]
                result = {
                    "dag": name,
                    "makespan": makespan,
                    "critical_path_min_cost": critical_path,
                    "slr": makespan / critical_path,
                    "speedup": graph_speedup,
                    "slack": graph_slack,
                }
                if detailed:
                    ids = ids_by_name[name]
                    order = outcome["order"][i].tolist()
                    starts = outcome["start"][i].tolist()
                    ends = outcome["aft"][i].tolist()
                    procs = outcome["proc"][i].tolist()
                    result["order"] = [ids[j] for j in order]
                    result["tasks"] = [
                        {"task_id": ids[j], "processor": procs[j], "start": starts[j], "finish": ends[j]}
                        for j in range(len(ids))
                    ]
                    algorithm_fields = strategy.detailed_fields(prepared, i, ids, order)
                    conflicts = algorithm_fields.keys() & (result.keys() | {"trace"})
                    if conflicts:
                        raise ValueError(f"Algorithm-specific detail fields conflict with common fields: {sorted(conflicts)}")
                    result.update(algorithm_fields)
                    result["trace"] = [
                        {
                            "task_id": ids[task],
                            "ready_tasks": [ids[j] for j, ready in enumerate(step["ready"][i].tolist()) if ready],
                            "data_ready": step["data_ready"][i].tolist(),
                            "est": step["est"][i].tolist(),
                            "eft": step["eft"][i].tolist(),
                            "processor_cost": step["processor_cost"][i].tolist(),
                        }
                        for task, step in zip(order, outcome["trace"])
                    ]
                results.append(result)
            completed += len(part["names"])
            if progress_interval is not None and (
                completed >= next_report or completed == total
            ):
                print(
                    f"Progress: {completed}/{total} DAGs",
                    file=sys.stderr,
                    flush=True,
                )
                next_report = (completed // progress_interval + 1) * progress_interval
    results.sort(key=lambda result: result["dag"])
    result = {
        "scheduler": policy,
        "device": str(device),
        "count": len(results),
        "mean_makespan": sum(result["makespan"] for result in results) / len(results),
        "mean_slr": sum(result["slr"] for result in results) / len(results),
        "mean_speedup": sum(result["speedup"] for result in results) / len(results),
        "mean_slack": sum(result["slack"] for result in results) / len(results),
        "results": results,
    }
    result["algorithm"] = algorithm
    return result


def write_summary_json(file, result, started_at=None, detailed=False):
    encoder = json.JSONEncoder(ensure_ascii=False, indent=2, allow_nan=False)
    file.write("{\n")
    for index, (key, value) in enumerate(result.items()):
        if index:
            file.write(",\n")
        file.write(f"  {json.dumps(key, ensure_ascii=False)}: ")
        if key == "results" and not detailed:
            file.write("[\n")
            for result_index, dag_result in enumerate(value):
                if result_index:
                    file.write(",\n")
                file.write("    ")
                json.dump(dag_result, file, ensure_ascii=False, allow_nan=False)
            file.write("\n  ]")
        else:
            for chunk in encoder.iterencode(value):
                file.write(chunk.replace("\n", "\n  "))
    elapsed = None
    if started_at is not None:
        file.flush()
        elapsed = int(time.perf_counter() - started_at)
        if result:
            file.write(",\n")
        file.write(f'  "total_runtime_seconds": {elapsed}')
    file.write("\n}")
    return elapsed


def check_output_not_input(output, paths):
    target = output.resolve()
    parents = {}
    for path in paths:
        by_name = parents.setdefault(path.parent, {})
        by_name.setdefault(os.path.normcase(path.name), []).append(path)

    # Regular files are compared by directory and name; links still need their real paths resolved.
    for parent, by_name in parents.items():
        if parent.resolve() == target.parent:
            for candidate in by_name.get(os.path.normcase(target.name), []):
                if candidate.resolve() == target:
                    raise ValueError("The output file must not overwrite an input DAG")
        with os.scandir(parent) as entries:
            for entry in entries:
                candidates = by_name.get(os.path.normcase(entry.name))
                if not candidates:
                    continue
                is_link = entry.is_symlink()
                if os.name == "nt" and not is_link:
                    attributes = entry.stat(follow_symlinks=False).st_file_attributes
                    is_link = bool(attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)
                if is_link:
                    for candidate in candidates:
                        if candidate.resolve() == target:
                            raise ValueError("The output file must not overwrite an input DAG")


def main(started_at=None, *, dag_file_pattern="*.ini", dag_parser=None):
    if started_at is None:
        started_at = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--algorithm", choices=tuple(BUILTIN_ALGORITHMS), required=True,
                        help="Built-in list-scheduling algorithm to run")
    parser.add_argument("--dag-dir", default="dags", help="Directory containing the input DAG files")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--pipeline-workers", type=int, default=4,
                        help="Number of CPU worker processes for the input pipeline (default: 4; 0 disables the pipeline)")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda")
    parser.add_argument("--policy", choices=SCHEDULING_POLICIES, default="append-only",
                        help="Processor timeline policy: append after the last task or insert into the earliest feasible gap")
    parser.add_argument("--output", default="simulation_results/results.json")
    parser.add_argument("--detailed", action="store_true",
                        help="Include prediction matrices and per-step candidate processor details in the output")
    args = parser.parse_args()
    if args.pipeline_workers < 0:
        parser.error("--pipeline-workers must be greater than or equal to 0")
    timer = StageTimer("Prepare input: check output path")
    dag_dir = Path(args.dag_dir)
    if not dag_dir.is_dir():
        raise FileNotFoundError(f"DAG directory does not exist: {dag_dir}")
    output = Path(args.output)
    protected = [*dag_dir.glob(dag_file_pattern)]
    check_output_not_input(output, protected)
    timer.finish()
    if args.pipeline_workers > 0:
        from .simulation_pipeline import pipeline_groups

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
        timer = StageTimer("Pipeline: read, prepare, simulate and assemble results", device)
        ids_by_name = {}
        with closing(pipeline_groups(
            sorted(protected), device, args.batch_size, args.pipeline_workers, ids_by_name, dag_parser,
            report_batches=True,
        )) as groups:
            result = simulate_groups(
                groups, ids_by_name, len(protected), device, args.batch_size,
                args.detailed, PROGRESS_INTERVAL, args.policy, args.algorithm,
            )
        timer.finish()
    else:
        timer = StageTimer("Load DAGs: enumerate, read and parse")
        samples, skipped = load_dag_samples(
            dag_dir,
            progress_interval=PROGRESS_INTERVAL,
            file_pattern=dag_file_pattern,
            dag_parser=dag_parser,
        )
        timer.finish()
        print(f"DAGs loaded: {len(samples)}, skipped: {len(skipped)}", flush=True)
        if skipped:
            raise ValueError("Failed to parse DAGs:\n" + "\n".join(f"{name}: {error}" for name, error in skipped))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
        result = run_simulation(
            samples,
            dag_dir,
            device,
            args.batch_size,
            args.detailed,
            progress_interval=PROGRESS_INTERVAL,
            policy=args.policy,
            report_stages=True,
            algorithm=args.algorithm,
        )
    timer = StageTimer("Write results: JSON file")
    result["dag_dir"] = str(dag_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        total_runtime = write_summary_json(file, result, started_at, args.detailed)
    timer.finish()
    print(f"Simulated {result['count']} DAGs; mean makespan={result['mean_makespan']:.4f}, "
          f"mean SLR={result['mean_slr']:.4f}, mean speedup={result['mean_speedup']:.4f}, "
          f"mean slack={result['mean_slack']:.4f}; results: {output}")
    print(f"Total runtime: {total_runtime} s")


if __name__ == "__main__":
    main(PROGRAM_STARTED_AT)
