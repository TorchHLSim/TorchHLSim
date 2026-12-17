import argparse
import csv
import html
import json
import math
import re
import sys
from pathlib import Path


DETAIL_KEYS = {"order", "tasks", "trace"}
METRICS = {
    "slr": "Average SLR",
    "speedup": "Average Speedup",
    "slack": "Average Slack",
}
ALGORITHM_ORDER = ("heft", "cpop", "peft", "ppts", "lookahead", "ippts")
ALGORITHM_COLORS = {
    "heft": "#4056a1",
    "cpop": "#c5b82e",
    "peft": "#e31a1c",
    "ppts": "#18aaa7",
    "lookahead": "#178443",
    "ippts": "#a04492",
}
PALETTE = ("#4056a1", "#c5b82e", "#18aaa7", "#a04492", "#178443", "#e31a1c")
MAKESPAN_EQUAL_TOLERANCE = 1e-6


def _is_detailed_json(path):
    with path.open("r", encoding="utf-8") as file:
        prefix = file.read(1024 * 1024)
    return any(re.search(r'"' + key + r'"\s*:', prefix) for key in DETAIL_KEYS)


def _load_result_files(results_dir, scheduler=None, device=None):
    paths = sorted(results_dir.glob("*.json"), key=lambda path: path.name)
    if not paths:
        raise ValueError(f"No JSON result files found in {results_dir}")

    candidates = []
    for path in paths:
        if _is_detailed_json(path):
            continue

        with path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
            raise ValueError(f"Invalid simulation result JSON: {path}")

        result_scheduler = payload.get("scheduler")
        result_device = payload.get("device")
        algorithm = payload.get("algorithm")
        if not all(isinstance(value, str) and value for value in (result_scheduler, result_device, algorithm)):
            raise ValueError(f"Missing algorithm, scheduler, or device metadata: {path}")

        if scheduler is not None and result_scheduler != scheduler:
            continue
        if device is not None and result_device != device:
            continue

        rows = {}
        for item in payload["results"]:
            if not isinstance(item, dict):
                raise ValueError(f"Invalid DAG result in {path}")
            name = item.get("dag")
            if not isinstance(name, str) or not name:
                raise ValueError(f"Missing DAG name in {path}")
            if name in rows:
                raise ValueError(f"Duplicate DAG name {name!r} in {path}")
            for metric in ("makespan", "slr", "speedup", "slack"):
                value = item.get(metric)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f"Invalid {metric} for {name!r} in {path}")
            rows[name] = item
        if not rows:
            raise ValueError(f"No DAG results in {path}")

        candidates.append(
            {
                "path": path,
                "payload": payload,
                "algorithm": algorithm.lower(),
                "scheduler": result_scheduler,
                "device": result_device,
                "rows": rows,
            }
        )

    if not candidates:
        filters = f"scheduler={scheduler!r}, device={device!r}"
        raise ValueError(f"No non-detail JSON results match {filters}")

    schedulers = {item["scheduler"] for item in candidates}
    devices = {item["device"] for item in candidates}
    if len(schedulers) != 1 or len(devices) != 1:
        raise ValueError(
            "The selected result files mix scheduling policies or devices. "
            "Use --scheduler and --device to select one comparable experiment set."
        )

    seen_algorithms = {}
    for item in candidates:
        algorithm = item["algorithm"]
        if algorithm in seen_algorithms:
            raise ValueError(
                f"Multiple result files for algorithm {algorithm!r}: "
                f"{seen_algorithms[algorithm].name} and {item['path'].name}. "
                "Select a single experiment set."
            )
        seen_algorithms[algorithm] = item["path"]

    if len(candidates) < 2:
        raise ValueError("At least two algorithms are required for pairwise comparison.")
    return candidates


def _common_dag_names(candidates):
    common = set(candidates[0]["rows"])
    for candidate in candidates[1:]:
        common.intersection_update(candidate["rows"])
    if not common:
        raise ValueError("The selected result files have no DAG filenames in common.")
    return sorted(common)


def _task_count_for_dag(dag_name, dag_dir):
    match = re.match(r"^dag_(\d+)(?:_|\.|$)", dag_name)
    if match:
        return int(match.group(1))

    if dag_dir is None:
        raise ValueError(
            f"Cannot infer task count from {dag_name!r}; provide --dag-dir "
            "or ensure the result JSON contains a usable dag_dir."
        )
    dag_path = dag_dir / dag_name
    if not dag_path.is_file():
        raise FileNotFoundError(
            f"Cannot count task records for {dag_name!r}: {dag_path}. "
            "Pass the DAG input folder with --dag-dir."
        )

    with dag_path.open("r", encoding="utf-8-sig") as file:
        task_count = sum(1 for line in file if line.split()[:1] == ["task"])
    if task_count <= 0:
        raise ValueError(f"No task records found in {dag_path}")
    return task_count


def _resolve_dag_dir(candidate, override):
    raw_path = override if override is not None else candidate["payload"].get("dag_dir")
    if not raw_path:
        return None
    path = Path(raw_path)
    if not path.is_absolute():
        path = Path.cwd() / path
    return path


def _ordered_algorithms(candidates, algorithm_order=None):
    present = {candidate["algorithm"] for candidate in candidates}
    preferred = ALGORITHM_ORDER if algorithm_order is None else algorithm_order
    if any(not isinstance(algorithm, str) or not algorithm for algorithm in preferred):
        raise ValueError("Algorithm order must contain nonempty names.")
    preferred = [algorithm.lower() for algorithm in preferred]
    if len(set(preferred)) != len(preferred):
        raise ValueError("Algorithm order must not contain duplicates.")
    ordered = [algorithm for algorithm in preferred if algorithm in present]
    ordered.extend(algorithm for algorithm in ALGORITHM_ORDER if algorithm in present and algorithm not in ordered)
    ordered.extend(sorted(present.difference(ordered)))
    return ordered


def _display_algorithm(algorithm):
    known_names = {
        "heft": "HEFT",
        "cpop": "CPOP",
        "peft": "PEFT",
        "ppts": "PPTS",
        "lookahead": "Lookahead",
        "ippts": "IPPTS",
    }
    return known_names.get(algorithm, algorithm)


def _mean(values):
    return sum(values) / len(values)


def _pairwise_makespan_rows(algorithms, rows_by_algorithm, dag_names):
    output = []
    count = len(dag_names)
    for left in algorithms:
        for right in algorithms:
            if left == right:
                continue
            better = worse = equal = 0
            for name in dag_names:
                left_value = rows_by_algorithm[left][name]["makespan"]
                right_value = rows_by_algorithm[right][name]["makespan"]
                difference = left_value - right_value
                if abs(difference) <= MAKESPAN_EQUAL_TOLERANCE:
                    equal += 1
                elif difference < 0:
                    better += 1
                else:
                    worse += 1
            output.append(
                {
                    "algorithm": _display_algorithm(left),
                    "compared_with": _display_algorithm(right),
                    "dag_count": count,
                    "better_count": better,
                    "better_percent": 100 * better / count,
                    "worse_count": worse,
                    "worse_percent": 100 * worse / count,
                    "equal_count": equal,
                    "equal_percent": 100 * equal / count,
                }
            )
    return output


def _write_csv(path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _nice_axis_max(maximum):
    if maximum <= 0:
        return 1.0
    target = maximum * 1.08
    scale = 10 ** math.floor(math.log10(target))
    for multiplier in (1, 2, 2.5, 5, 10):
        bound = multiplier * scale
        if bound >= target:
            return bound
    return 10 * scale


def _write_svg_chart(path, title, y_label, categories, algorithms, means):
    width = max(960, 74 * len(categories) + 150)
    height = 620
    left, right, top, bottom = 88, width - 32, 112, height - 76
    plot_width = right - left
    plot_height = bottom - top
    values = [means[(algorithm, category)] for algorithm in algorithms for category in categories]
    axis_max = _nice_axis_max(max(values, default=0))
    colors = {
        algorithm: ALGORITHM_COLORS.get(algorithm, PALETTE[index % len(PALETTE)])
        for index, algorithm in enumerate(algorithms)
    }
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="Arial, sans-serif" fill="#111">',
        f'<text x="{width / 2:g}" y="30" text-anchor="middle" font-size="21">'
        f'{html.escape(title)}</text>',
    ]

    legend_y = 63
    legend_item_width = plot_width / max(1, len(algorithms))
    legend_x = left
    parts.append(
        f'<rect x="{legend_x - 8:g}" y="{legend_y - 20}" width="{plot_width + 16:g}" '
        'height="30" fill="white" stroke="#222" stroke-width="1"/>'
    )
    for index, algorithm in enumerate(algorithms):
        item_x = legend_x + index * legend_item_width + 5
        label = _display_algorithm(algorithm)
        parts.append(
            f'<rect x="{item_x:g}" y="{legend_y - 12}" width="16" height="14" '
            f'fill="{colors[algorithm]}" stroke="#222" stroke-width="0.5"/>'
        )
        parts.append(
            f'<text x="{item_x + 22:g}" y="{legend_y:g}" font-size="14">'
            f'{html.escape(label)}</text>'
        )

    for tick in range(6):
        value = axis_max * tick / 5
        y = bottom - plot_height * tick / 5
        parts.append(
            f'<line x1="{left}" y1="{y:g}" x2="{right}" y2="{y:g}" '
            'stroke="#d4d4d4" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 10}" y="{y + 4:g}" text-anchor="end" font-size="13">'
            f'{value:.4g}</text>'
        )

    slot_width = plot_width / len(categories)
    available_group_width = slot_width * 0.78
    bar_width = available_group_width / max(1, len(algorithms)) * 0.88
    for category_index, category in enumerate(categories):
        center = left + slot_width * (category_index + 0.5)
        group_width = bar_width * len(algorithms)
        for algorithm_index, algorithm in enumerate(algorithms):
            value = means[(algorithm, category)]
            bar_height = plot_height * value / axis_max
            x = center - group_width / 2 + algorithm_index * bar_width
            y = bottom - bar_height
            parts.append(
                f'<rect x="{x:g}" y="{y:g}" width="{bar_width * 0.9:g}" '
                f'height="{bar_height:g}" fill="{colors[algorithm]}" '
                'stroke="#222" stroke-width="0.5"/>'
            )
        parts.append(
            f'<text x="{center:g}" y="{bottom + 23}" text-anchor="middle" font-size="13">'
            f'{category}</text>'
        )

    parts.extend(
        [
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#111"/>',
            f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#111"/>',
            f'<text x="{(left + right) / 2:g}" y="{height - 24}" '
            'text-anchor="middle" font-size="16">Number of tasks</text>',
            f'<text x="23" y="{(top + bottom) / 2:g}" text-anchor="middle" '
            'font-size="16" transform="rotate(-90 23 '
            f'{(top + bottom) / 2:g})">{html.escape(y_label)}</text>',
            "</g>",
            "</svg>",
        ]
    )
    path.write_text("\n".join(parts), encoding="utf-8")


def analyze_results(results_dir, output_dir=None, scheduler=None, device=None, dag_dir=None, algorithm_order=None):
    results_dir = Path(results_dir)
    if not results_dir.is_dir():
        raise FileNotFoundError(f"Result folder does not exist: {results_dir}")

    candidates = _load_result_files(results_dir, scheduler=scheduler, device=device)
    baseline = candidates[0]
    dag_names = _common_dag_names(candidates)
    if any(set(candidate["rows"]) != set(dag_names) for candidate in candidates):
        print(
            f"Using {len(dag_names)} common DAGs from baseline {baseline['path'].name}; "
            "DAG filenames not present in every selected result are excluded.",
            file=sys.stderr,
        )

    source_dir = _resolve_dag_dir(baseline, dag_dir)
    task_counts = {name: _task_count_for_dag(name, source_dir) for name in dag_names}
    algorithms = _ordered_algorithms(candidates, algorithm_order)
    rows_by_algorithm = {
        candidate["algorithm"]: candidate["rows"] for candidate in candidates
    }
    categories = sorted(set(task_counts.values()))

    means = {}
    summary_rows = []
    for category in categories:
        category_names = [name for name in dag_names if task_counts[name] == category]
        for algorithm in algorithms:
            metric_means = {
                metric: _mean(
                    [rows_by_algorithm[algorithm][name][metric] for name in category_names]
                )
                for metric in METRICS
            }
            for metric, value in metric_means.items():
                means[(algorithm, category, metric)] = value
            summary_rows.append(
                {
                    "number_of_tasks": category,
                    "algorithm": _display_algorithm(algorithm),
                    "dag_count": len(category_names),
                    "mean_slr": metric_means["slr"],
                    "mean_speedup": metric_means["speedup"],
                    "mean_slack": metric_means["slack"],
                }
            )

    output_dir = Path(output_dir) if output_dir is not None else results_dir / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(
        output_dir / "metrics_by_number_of_tasks.csv",
        ("number_of_tasks", "algorithm", "dag_count", "mean_slr", "mean_speedup", "mean_slack"),
        summary_rows,
    )

    for metric, title in METRICS.items():
        chart_means = {
            (algorithm, category): means[(algorithm, category, metric)]
            for algorithm in algorithms
            for category in categories
        }
        _write_svg_chart(
            output_dir / f"mean_{metric}_by_number_of_tasks.svg",
            f"{title} by Number of tasks",
            title,
            categories,
            algorithms,
            chart_means,
        )

    pairwise_rows = _pairwise_makespan_rows(algorithms, rows_by_algorithm, dag_names)
    _write_csv(
        output_dir / "pobs_makespan.csv",
        (
            "algorithm",
            "compared_with",
            "dag_count",
            "better_count",
            "better_percent",
            "worse_count",
            "worse_percent",
            "equal_count",
            "equal_percent",
        ),
        pairwise_rows,
    )

    print(
        f"Analyzed {len(dag_names)} common DAGs across {len(algorithms)} algorithms "
        f"(scheduler={baseline['scheduler']}, device={baseline['device']})."
    )
    print(f"Output: {output_dir}")
    return output_dir


def main():
    parser = argparse.ArgumentParser(
        description="Create metric charts by number of tasks and pairwise makespan data from result JSON files."
    )
    parser.add_argument("results_dir", help="Folder containing simulation result JSON files")
    parser.add_argument("--output-dir", help="Output folder (default: <results_dir>\\analysis)")
    parser.add_argument("--scheduler", help="Select one scheduler policy, e.g. insertion")
    parser.add_argument("--device", help="Select one device, e.g. cpu or cuda")
    parser.add_argument(
        "--dag-dir",
        help="DAG input folder for filenames without a leading task count; otherwise infers the count from the filename or JSON metadata",
    )
    parser.add_argument(
        "--algorithm-order", nargs="+",
        help="Preferred display order of algorithm names; remaining algorithms follow the default order",
    )
    args = parser.parse_args()
    analyze_results(
        args.results_dir,
        output_dir=args.output_dir,
        scheduler=args.scheduler,
        device=args.device,
        dag_dir=args.dag_dir,
        algorithm_order=args.algorithm_order,
    )


if __name__ == "__main__":
    main()
