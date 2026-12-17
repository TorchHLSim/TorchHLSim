import contextlib
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch_geometric.data import Data

from torchhlsim.data_utils import PROGRESS_INTERVAL, _pad_successors, group_dags_by_shape, load_dag_samples, parse_task_comm_file, parse_task_comm_text
from torchhlsim.data_utils import _build_successors
from torchhlsim.scheduler import critical_path_min_cost, schedule_metrics
from torchhlsim.simulate import BUILTIN_ALGORITHMS, check_output_not_input, main, run_simulation, simulate_groups, write_summary_json
from torchhlsim.simulation_pipeline import _prepare_chunk, pipeline_groups


EXAMPLE = """\
task 10 2 3
task 20 4 1
task 30 3 2
comm 10 20 2
comm 10 30 1
"""


def _recording_parser(path):
    with (path.parent / "parsed.txt").open("a", encoding="utf-8") as file:
        file.write(path.name + "\n")
    return parse_task_comm_file(path)


class SimulationEntryTests(unittest.TestCase):
    def test_root_entry_reexports_simulator_api(self):
        import simulate

        self.assertIs(simulate.main, main)
        self.assertIs(simulate.run_simulation, run_simulation)
        self.assertIs(simulate.BUILTIN_ALGORITHMS, BUILTIN_ALGORITHMS)

    def test_output_check_preserves_inputs_and_existing_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            nested = root / "dags" / "nested"
            nested.mkdir(parents=True)
            inputs = [nested / "a.ini", nested / "b.ini"]
            for path in inputs:
                path.write_text("task 1 1\n", encoding="utf-8")
            output = root / "result.json"
            output.write_text("existing", encoding="utf-8")
            original_resolve = Path.resolve
            calls = []

            def tracked_resolve(path, *args, **kwargs):
                calls.append(path)
                return original_resolve(path, *args, **kwargs)

            with patch.object(Path, "resolve", tracked_resolve):
                check_output_not_input(output, inputs)
            self.assertEqual(len(calls), 2)
            self.assertEqual(output.read_text(encoding="utf-8"), "existing")
            with self.assertRaisesRegex(ValueError,             "must not overwrite an input DAG"):
                check_output_not_input(inputs[0], inputs)
            check_output_not_input(root / "new.json", inputs)

    def test_output_check_rejects_input_and_output_symlink_aliases(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dags = root / "dags"
            dags.mkdir()
            source = dags / "source.ini"
            source.write_text("task 1 1\n", encoding="utf-8")
            output_alias = root / "output.json"
            outside = root / "external.json"
            outside.write_text("existing", encoding="utf-8")
            input_alias = dags / "alias.ini"
            try:
                output_alias.symlink_to(source)
                input_alias.symlink_to(outside)
            except OSError as exc:
                if getattr(exc, "winerror", None) != 1314:
                    raise
                self.skipTest(f"Cannot create symlink: {exc}")

            with self.assertRaisesRegex(ValueError, "must not overwrite an input DAG"):
                check_output_not_input(output_alias, [source])
            with self.assertRaisesRegex(ValueError, "must not overwrite an input DAG"):
                check_output_not_input(outside, [input_alias])
            self.assertEqual(outside.read_text(encoding="utf-8"), "existing")

    @unittest.skipUnless(os.name == "nt", "Windows junction test")
    def test_output_check_rejects_junction_alias(self):
        import _winapi

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "target"
            target.mkdir()
            alias = root / "alias.ini"
            _winapi.CreateJunction(str(target), str(alias))
            try:
                with self.assertRaisesRegex(ValueError, "must not overwrite an input DAG"):
                    check_output_not_input(target, [alias])
                with self.assertRaisesRegex(ValueError, "must not overwrite an input DAG"):
                    check_output_not_input(target, [alias.with_name("ALIAS.INI")])
                source = target / "source.ini"
                source.write_text("task 1 1\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "must not overwrite an input DAG"):
                    check_output_not_input(alias / source.name, [source])
                with self.assertRaisesRegex(ValueError, "must not overwrite an input DAG"):
                    check_output_not_input(source, [alias / source.name])
            finally:
                os.rmdir(alias)

    def test_cli_rejects_output_equal_to_input(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "source.ini")
            source.write_text("task 1 1\n", encoding="utf-8")
            arguments = [
                "simulate.py", "--algorithm", "heft", "--dag-dir", directory,
                "--device", "cpu", "--output", str(source),
            ]
            with patch("sys.argv", arguments):
                with self.assertRaisesRegex(ValueError,                 "must not overwrite an input DAG"):
                    main()
            self.assertEqual(source.read_text(encoding="utf-8"), "task 1 1\n")

    def test_pipeline_matches_all_algorithms_and_details(self):
        chain = (
            "task 1 4 2\ntask 2 3 6\ntask 3 5 1\ntask 4 2 7\n"
            "comm 1 2 1\ncomm 2 3 1\ncomm 3 4 1\n"
        )
        graphs = [EXAMPLE, chain, "task 42 3\n", EXAMPLE + "comm 10 20 2\n", chain, EXAMPLE, chain]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for i, graph in enumerate(graphs):
                (root / f"{i}.ini").write_text(graph, encoding="utf-8")
            with self.assertWarnsRegex(UserWarning, "Merged 1 duplicate edges"):
                samples, skipped = load_dag_samples(root)
            self.assertEqual(skipped, [])
            devices = [torch.device("cpu")]
            if torch.cuda.is_available():
                devices.append(torch.device("cuda"))
            for device in devices:
                ids = {}
                with patch("torchhlsim.simulation_pipeline._CHUNK_SIZE", 2):
                    with self.assertWarnsRegex(UserWarning, "Merged 1 duplicate edges"):
                        groups = list(pipeline_groups(sorted(root.glob("*.ini")), device, 3, 2, ids))
                self.assertEqual(sum(len(group["names"]) for group in groups), len(graphs))
                for algorithm in BUILTIN_ALGORITHMS:
                    for policy in ("append-only", "insertion"):
                        with self.subTest(device=device, algorithm=algorithm, policy=policy):
                            actual = simulate_groups(groups, ids, len(graphs), device, 3, True, None, policy, algorithm)
                            expected = run_simulation(samples, root, device, 3, True, policy=policy, algorithm=algorithm)
                            self.assertEqual(actual, expected)

    def test_pipeline_yields_before_all_files_are_parsed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for i in range(20):
                (root / f"{i:02}.ini").write_text("task 1 1\n", encoding="utf-8")
            with patch("torchhlsim.simulation_pipeline._CHUNK_SIZE", 2), patch("torchhlsim.simulation_pipeline._BUFFER_BYTES", 1):
                with contextlib.closing(pipeline_groups(
                    sorted(root.glob("*.ini")), torch.device("cpu"), 10, 1, {}, _recording_parser
                )) as groups:
                    self.assertEqual(len(next(groups)["names"]), 2)
                    parsed = (root / "parsed.txt").read_text(encoding="utf-8").splitlines()
                    self.assertLess(len(parsed), 20)

    def test_pipeline_errors_do_not_overwrite_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dags = root / "dags"
            dags.mkdir()
            invalid = dags / "invalid.ini"
            output = root / "result.json"
            output.write_text("existing", encoding="utf-8")
            command = [
                sys.executable, "simulate.py", "--algorithm", "heft", "--dag-dir", str(dags),
                "--device", "cpu", "--pipeline-workers", "1", "--output", str(output),
            ]
            for text, expected in (
                ("task 1 nope\n", "invalid.ini"),
                ("task 1 -1\n", "execution costs must be finite and non-negative"),
                ("task 1 1\ntask 2 1\ncomm 1 2 1\ncomm 2 1 1\n", "invalid.ini: The input graph contains a cycle"),
                ("task 1 0\n", "Critical-path cost must be positive and finite"),
            ):
                invalid.write_text(text, encoding="utf-8")
                completed = subprocess.run(
                    command, capture_output=True, text=True, encoding="utf-8",
                    env=dict(os.environ, PYTHONIOENCODING="utf-8"),
                )
                self.assertNotEqual(completed.returncode, 0)
                self.assertIn(expected, completed.stderr)
                self.assertEqual(output.read_text(encoding="utf-8"), "existing")

    def test_invalid_critical_path_error_names_only_offending_dags(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for i in range(6):
                (root / f"ok{i}.ini").write_text("task 1 1 2\ntask 2 1 2\ncomm 1 2 1\n", encoding="utf-8")
            (root / "zero.ini").write_text("task 1 0 0\ntask 2 0 0\ncomm 1 2 1\n", encoding="utf-8")
            samples, _ = load_dag_samples(root)
            groups = group_dags_by_shape(samples, device=torch.device("cpu"))
            with self.assertRaises(ValueError) as caught:
                simulate_groups(groups.values(), {}, 7, torch.device("cpu"), 32, False, None, "insertion", "heft")
            self.assertIn("zero.ini", str(caught.exception))
            self.assertNotIn("ok0.ini", str(caught.exception))

    def test_pipeline_rejects_unpicklable_parser(self):
        with self.assertRaisesRegex(ValueError,         "picklable"):
            list(pipeline_groups([Path("x.ini")], torch.device("cpu"), 1, 1, {}, lambda path: path))

    def test_pipeline_rejects_duplicate_names(self):
        paths = [Path("one") / "x.ini", Path("two") / "x.ini"]
        with self.assertRaisesRegex(ValueError, "Duplicate DAG file name in the pipeline input: x.ini"):
            list(pipeline_groups(paths, torch.device("cpu"), 1, 1, {}))

    def test_pipeline_rejects_invalid_worker_count(self):
        with self.assertRaisesRegex(ValueError, "pipeline workers"):
            list(pipeline_groups([Path("x.ini")], torch.device("cpu"), 1, 0, {}))

    def test_pipeline_rejects_non_cpu_parser_tensors(self):
        def parser(_):
            data, _, _ = parse_task_comm_text("task 1 1\n")
            data.x = data.x.to("meta")
            return data

        with self.assertRaisesRegex(ValueError, "x must be a CPU tensor"):
            _prepare_chunk([Path("x.ini")], parser)

    def test_pipeline_preparation_does_not_track_gradients(self):
        def parser(_):
            data, _, _ = parse_task_comm_text("task 1 1\n")
            data.x.requires_grad_(True)
            return data

        packed, _, _ = _prepare_chunk([Path("x.ini")], parser)
        self.assertEqual(packed[0][3]["w_batch"].tolist(), [[[1.0]]])

    def test_cli_requires_explicit_algorithm(self):
        command = [sys.executable, "simulate.py", "--device", "cpu"]
        completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("--algorithm", completed.stderr)

    def test_pipeline_worker_modes_and_invalid_values(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "sample.ini").write_text(EXAMPLE, encoding="utf-8")
            output = root / "result.json"
            base = [
                "simulate.py", "--algorithm", "heft", "--dag-dir", str(root),
                "--device", "cpu", "--output", str(output), "--detailed",
            ]
            results = []
            for options, workers in (([], 4), (["--pipeline-workers", "1"], 1),
                                     (["--pipeline-workers", "0"], 0)):
                with self.subTest(workers=workers), \
                        patch("sys.argv", base + options), \
                        patch("torchhlsim.simulation_pipeline.pipeline_groups", wraps=pipeline_groups) as pipeline, \
                        contextlib.redirect_stdout(io.StringIO()), \
                        contextlib.redirect_stderr(io.StringIO()):
                    main()
                    if workers:
                        self.assertEqual(pipeline.call_args.args[3], workers)
                    else:
                        pipeline.assert_not_called()
                    result = json.loads(output.read_text(encoding="utf-8"))
                    result.pop("total_runtime_seconds")
                    results.append(result)
            self.assertEqual(results[0], results[1])
            self.assertEqual(results[0], results[2])

            existing = output.read_text(encoding="utf-8")
            for options in (["--pipeline-workers", "-1"], ["--pipeline"], ["--pipeline", "4"]):
                stderr = io.StringIO()
                with self.subTest(options=options), patch("sys.argv", base + options), \
                        contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as caught:
                    main()
                self.assertEqual(caught.exception.code, 2)
                self.assertIn("--pipeline", stderr.getvalue())
                self.assertEqual(output.read_text(encoding="utf-8"), existing)

    def test_cli_default_dataset_contains_runnable_example(self):
        repository = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results.json"
            command = [sys.executable, str(repository / "simulate.py"),
                       "--algorithm", "heft", "--device", "cpu", "--output", str(output)]
            completed = subprocess.run(
                command, cwd=repository, capture_output=True, text=True, encoding="utf-8",
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("Pipeline batches:", completed.stdout)
            result = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(result["count"], 1)
            self.assertEqual(result["results"][0]["dag"], "dag.ini")

    def test_cli_creates_default_output_directory(self):
        repository = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "dags").mkdir()
            shutil.copyfile(repository / "dags" / "dag.ini", root / "dags" / "dag.ini")
            command = [sys.executable, str(repository / "simulate.py"),
                       "--algorithm", "heft", "--device", "cpu"]
            completed = subprocess.run(
                command, cwd=root, capture_output=True, text=True, encoding="utf-8",
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            result = json.loads((root / "simulation_results" / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(result["count"], 1)

    def test_auto_repair_matches_repaired_dag_for_simulation(self):
        raw = (
            "// DAG generated by daggen\n  // command\n"
            "task 1 4 2\ntask 2 3 6\ntask 3 5 1\ntask 4 2 7\n"
            "comm 1 3 4\ncomm 2 3 3\n"
        )
        repaired = (
            "task 1 4 2\ntask 2 3 6\ntask 3 5 1\ntask 4 2 7\n"
            "task 5 0 0\ntask 6 0 0\n"
            "comm 1 3 4\ncomm 2 3 3\ncomm 3 6 0\n"
            "comm 4 6 0\ncomm 5 1 0\ncomm 5 2 0\ncomm 5 4 0\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw_dir, fixed_dir = root / "raw", root / "fixed"
            raw_dir.mkdir()
            fixed_dir.mkdir()
            (raw_dir / "sample.ini").write_text(raw, encoding="utf-8")
            (fixed_dir / "sample.ini").write_text(repaired, encoding="utf-8")
            raw_samples, raw_skipped = load_dag_samples(raw_dir)
            fixed_samples, fixed_skipped = load_dag_samples(fixed_dir)
            self.assertEqual(raw_skipped + fixed_skipped, [])
            raw_groups = group_dags_by_shape(raw_samples, device=torch.device("cpu"))
            fixed_groups = group_dags_by_shape(fixed_samples, device=torch.device("cpu"))
            self.assertEqual(raw_groups.keys(), fixed_groups.keys())
            for shape in raw_groups:
                for key, value in raw_groups[shape].items():
                    if isinstance(value, torch.Tensor):
                        self.assertTrue(torch.equal(value, fixed_groups[shape][key]), key)
                    else:
                        self.assertEqual(value, fixed_groups[shape][key])
            self.assertEqual(raw_samples[0]["data"].task_ids, [1, 2, 3, 4, 5, 6])
            for policy in ("append-only", "insertion"):
                with self.subTest(policy=policy):
                    actual = run_simulation(raw_samples, raw_dir, torch.device("cpu"), 1, True, policy=policy)
                    expected = run_simulation(fixed_samples, fixed_dir, torch.device("cpu"), 1, True, policy=policy)
                    self.assertEqual(actual, expected)

    def test_auto_repair_avoids_colliding_task_ids_and_preserves_fixed_graph(self):
        data, n, _ = parse_task_comm_text("task 1 1\ntask 3 2\n")
        self.assertEqual(n, 4)
        self.assertEqual(data.task_ids, [1, 3, 4, 5])
        self.assertEqual(data.edge_index.size(1), 4)
        chain = "task 1 2\ntask 2 3\ncomm 1 2 4\n"
        data, n, _ = parse_task_comm_text(chain)
        self.assertEqual(n, 2)
        self.assertEqual(data.task_ids, [1, 2])
        self.assertEqual(data.edge_index.size(1), 1)

    def test_auto_repair_entry_only_and_exit_only(self):
        examples = (
            (
                "task 1 1\ntask 2 2\ntask 3 3\ncomm 1 3 1\ncomm 2 3 2\n",
                "task 1 1\ntask 2 2\ntask 3 3\ntask 4 0\n"
                "comm 1 3 1\ncomm 2 3 2\ncomm 4 1 0\ncomm 4 2 0\n",
            ),
            (
                "task 1 1\ntask 2 2\ntask 3 3\ncomm 1 2 1\ncomm 1 3 2\n",
                "task 1 1\ntask 2 2\ntask 3 3\ntask 4 0\n"
                "comm 1 2 1\ncomm 1 3 2\ncomm 2 4 0\ncomm 3 4 0\n",
            ),
        )
        for raw, fixed in examples:
            with self.subTest(raw=raw):
                samples = [
                    {"name": "sample", "data": parse_task_comm_text(text)[0]}
                    for text in (raw, fixed)
                ]
                a, b = [next(iter(group_dags_by_shape([sample]).values())) for sample in samples]
                for key in a:
                    if isinstance(a[key], torch.Tensor):
                        self.assertTrue(torch.equal(a[key], b[key]), key)
                    else:
                        self.assertEqual(a[key], b[key])

    def test_metrics_match_independent_path_enumeration(self):
        rng = random.Random(543)
        for case in range(20):
            n, m = 6, 3
            w = [[rng.randrange(0, 10) for _ in range(m)] for _ in range(n)]
            proc = [rng.randrange(m) for _ in range(n)]
            edges = [(i, j, rng.randrange(0, 8)) for i in range(n) for j in range(i + 1, n)
                     if rng.random() < 0.4]
            makespan = 60.0
            preds, succs = [[] for _ in range(n)], [[] for _ in range(n)]
            adj, comm = torch.zeros(1, n, n, dtype=torch.bool), torch.zeros(1, n, n)
            for src, dst, cost in edges:
                effective = cost if proc[src] != proc[dst] else 0
                preds[dst].append((src, effective))
                succs[src].append((dst, effective))
                adj[0, src, dst], comm[0, src, dst] = True, cost

            def from_entry(task):
                return max((from_entry(pred) + w[pred][proc[pred]] + cost
                            for pred, cost in preds[task]), default=0)

            def to_exit(task):
                return w[task][proc[task]] + max(
                    (cost + to_exit(succ) for succ, cost in succs[task]), default=0
                )

            expected_speedup = min(sum(row[p] for row in w) for p in range(m)) / makespan
            expected_slack = sum(makespan - from_entry(i) - to_exit(i) for i in range(n)) / n
            tensors = (
                torch.tensor([w], dtype=torch.float), adj, comm, torch.tensor([proc]),
                torch.tensor([makespan]), torch.tensor([list(reversed(range(n)))]),
            )
            for device in ([torch.device("cpu"), torch.device("cuda")] if torch.cuda.is_available()
                           else [torch.device("cpu")]):
                with self.subTest(case=case, device=device):
                    speedup, slack = schedule_metrics(*(value.to(device) for value in tensors))
                    self.assertAlmostEqual(speedup.item(), expected_speedup, places=5)
                    self.assertAlmostEqual(slack.item(), expected_slack, places=5)

    def test_successor_preparation_matches_scalar_reference(self):
        rng = random.Random(217)
        for node_count in (0, 1, 5, 15):
            for _ in range(10):
                edges = [
                    (src, dst, rng.uniform(0, 20))
                    for src in range(node_count) for dst in range(src + 1, node_count)
                    if rng.random() < 0.4
                ]
                rng.shuffle(edges)
                edge_index = torch.tensor(
                    [[dst for _, dst, _ in edges], [src for src, _, _ in edges]],
                    dtype=torch.long,
                )
                edge_attr = torch.tensor([cost for _, _, cost in edges], dtype=torch.float).reshape(-1, 1)
                expected = [[] for _ in range(node_count)]
                for e in range(edge_index.size(1)):
                    expected[edge_index[1, e].item()].append(
                        (edge_index[0, e].item(), edge_attr[e, 0].item())
                    )
                actual = _build_successors(edge_index, edge_attr, node_count)
                self.assertEqual(actual, expected)

                width = max((len(row) for row in expected), default=0) + 2
                reference_idx = torch.zeros(node_count, width, dtype=torch.long)
                reference_mask = torch.zeros(node_count, width, dtype=torch.bool)
                reference_comm = torch.zeros(node_count, width, dtype=torch.float)
                for i, row in enumerate(expected):
                    for k, (succ, cost) in enumerate(row):
                        reference_idx[i, k] = succ
                        reference_mask[i, k] = True
                        reference_comm[i, k] = cost
                for got, want in zip(_pad_successors(actual, width),
                                     (reference_idx, reference_mask, reference_comm)):
                    self.assertTrue(torch.equal(got, want))

        for tensor in _pad_successors([[], []], 0):
            self.assertEqual(tuple(tensor.shape), (2, 0))

    def test_group_preparation_matches_original_implementation(self):
        def original_successors(edge_index, edge_attr, num_nodes):
            rows = [[] for _ in range(num_nodes)]
            for e in range(edge_index.size(1)):
                rows[edge_index[1, e].item()].append(
                    (edge_index[0, e].item(), edge_attr[e, 0].item())
                )
            return rows

        def original_pad(successors, width):
            idx = torch.zeros(len(successors), width, dtype=torch.long)
            mask = torch.zeros(len(successors), width, dtype=torch.bool)
            comm = torch.zeros(len(successors), width, dtype=torch.float)
            for i, row in enumerate(successors):
                for j, (successor, cost) in enumerate(row):
                    idx[i, j] = successor
                    mask[i, j] = True
                    comm[i, j] = cost
            return idx, mask, comm

        inputs = [
            "task 4 2 3\ntask 1 4 5\ntask 3 2 3\ncomm 1 4 2.5\ncomm 1 3 1.5",
            "task 3 7 8\ntask 1 2 3\ntask 4 1 2\ncomm 1 4 4.5",
            "task 9 2\n",
        ]
        samples = [
            {"name": str(i), "data": parse_task_comm_text(text)[0]}
            for i, text in enumerate(inputs)
        ]
        with patch("torchhlsim.data_utils._build_successors", original_successors):
            with patch("torchhlsim.data_utils._pad_successors", original_pad):
                expected = group_dags_by_shape(samples, device=torch.device("cpu"))
        actual = group_dags_by_shape(samples, device=torch.device("cpu"))
        self.assertEqual(actual.keys(), expected.keys())
        for shape in expected:
            for key, value in expected[shape].items():
                if isinstance(value, torch.Tensor):
                    self.assertTrue(torch.equal(actual[shape][key], value), (shape, key))
                else:
                    self.assertEqual(actual[shape][key], value)

    def test_cp_min_uses_ceft_path_then_minimum_execution_costs(self):
        w = torch.tensor([[[1.0, 1.0], [2.0, 18.0], [1.0, 9.0], [1.0, 1.0]]])
        adj = torch.zeros(1, 4, 4, dtype=torch.bool)
        comm = torch.zeros(1, 4, 4)
        adj[0, 0, 1] = adj[0, 0, 2] = True
        adj[0, 1, 3] = adj[0, 2, 3] = True
        comm[0, 2, 3] = 10.0
        order = torch.tensor([[3, 1, 2, 0]])

        successors = torch.tensor([[[1, 2], [3, 0], [3, 0], [0, 0]]])
        succ_mask = torch.tensor([[[True, True], [True, False], [True, False], [False, False]]])
        succ_comm = torch.zeros(1, 4, 2)
        succ_comm[0, 2, 0] = 10.0
        entry_mask = torch.tensor([[True, False, False, False]])
        task_order = torch.tensor([[0, 1, 2, 3]])
        cp_min = critical_path_min_cost(
            w, successors, succ_mask, succ_comm, entry_mask, task_order, order
        )

        # CEFT selects 0->2->3 (average cost plus communication = 17);
        # its minimum execution-cost sum is 3. Min-cost path selection picks 0->1->3 (sum 4).
        self.assertEqual(cp_min.tolist(), [3.0])

    def test_cp_min_breaks_equal_path_ties_by_task_file_order(self):
        data, _, _ = parse_task_comm_text("task 20 1 7\ntask 10 3 5")
        group = next(iter(group_dags_by_shape(
            [{"name": "ties.ini", "data": data}], device=torch.device("cpu")
        ).values()))

        cp_min = critical_path_min_cost(
            group["w_batch"], group["succ_idx_batch"], group["succ_mask_batch"],
            group["succ_comm_batch"], group["entry_mask_batch"],
            group["task_order_batch"], group["order_batch"],
        )

        self.assertEqual(cp_min.tolist(), [1.0])

    def test_summary_and_detailed_results(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "sample.ini").write_text(EXAMPLE, encoding="utf-8")
            samples, skipped = load_dag_samples(directory)
            self.assertFalse(skipped)
            summary = run_simulation(samples, directory, torch.device("cpu"), 1)
            detailed = run_simulation(samples, directory, torch.device("cpu"), 1, True)

        fields = {"dag", "makespan", "critical_path_min_cost", "slr", "speedup", "slack"}
        self.assertEqual(set(summary["results"][0]), fields)
        self.assertEqual(summary["results"][0], {key: detailed["results"][0][key] for key in fields})
        self.assertTrue({"order", "tasks", "rank", "trace"}
                        <= detailed["results"][0].keys())
        self.assertEqual(summary["mean_makespan"], detailed["mean_makespan"])
        self.assertEqual(summary["mean_slr"], detailed["mean_slr"])

    def test_main_accepts_custom_file_pattern_and_dag_parser(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dags = root / "dags"
            dags.mkdir()
            (dags / "custom.graph").write_text(
                json.dumps({"task_id": 42, "cost": 3}), encoding="utf-8"
            )
            output = root / "result.json"

            def parser(path):
                payload = json.loads(path.read_text(encoding="utf-8"))
                data = Data()
                data.x = torch.tensor([[payload["cost"]]], dtype=torch.float)
                data.task_order = torch.tensor([0], dtype=torch.long)
                data.task_ids = [payload["task_id"]]
                data.edge_index = torch.empty((2, 0), dtype=torch.long)
                data.edge_attr = torch.empty((0, 1), dtype=torch.float)
                data.duplicate_edges = 0
                return data

            arguments = [
                "simulate.py",
                "--algorithm", "heft",
                "--dag-dir", str(dags),
                "--device", "cpu",
                "--output", str(output),
            ]
            with patch("sys.argv", arguments[:]):
                with self.assertRaisesRegex(ValueError,                 "picklable"):
                    main(dag_file_pattern="*.graph", dag_parser=parser)
            self.assertFalse(output.exists())
            with patch("sys.argv", arguments + ["--pipeline-workers", "0"]):
                main(dag_file_pattern="*.graph", dag_parser=parser)

            result = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(result["count"], 1)
            self.assertEqual(result["results"][0]["dag"], "custom.graph")
            self.assertEqual(result["results"][0]["makespan"], 3)

    def test_cli_summary_one_dag_per_line(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dags = root / "dags"
            dags.mkdir()
            for name in ("a.ini", "b.ini"):
                (dags / name).write_text(EXAMPLE, encoding="utf-8")
            output = root / "result.json"
            command = [sys.executable, "simulate.py", "--algorithm", "heft", "--dag-dir", str(dags), "--device", "cpu",
                       "--output", str(output)]
            env = dict(os.environ, PYTHONIOENCODING="utf-8")
            completed = subprocess.run(
                command, check=True, capture_output=True, text=True, encoding="utf-8", env=env
            )
            text = output.read_text(encoding="utf-8")
            result = json.loads(text)
            self.assertEqual(result["count"], 2)
            self.assertIsInstance(result["total_runtime_seconds"], int)
            self.assertIn(f"Total runtime: {result['total_runtime_seconds']} s", completed.stdout)
            lines = [line.strip().rstrip(",") for line in text.splitlines() if '"dag":' in line]
            self.assertEqual(len(lines), 2)
            for line, item in zip(lines, result["results"]):
                self.assertEqual(json.loads(line), item)
                self.assertEqual(set(item), {"dag", "makespan", "critical_path_min_cost", "slr", "speedup", "slack"})

            subprocess.run(command + ["--detailed"], check=True, capture_output=True,
                           text=True, encoding="utf-8", env=env)
            detailed_text = output.read_text(encoding="utf-8")
            detailed = json.loads(detailed_text)
            self.assertEqual(detailed_text, json.dumps(detailed, ensure_ascii=False, indent=2, allow_nan=False))
            self.assertIn("tasks", detailed["results"][0])
            self.assertEqual(detailed["scheduler"], "append-only")

            subprocess.run(command + ["--detailed", "--policy", "insertion"], check=True,
                           capture_output=True, text=True, encoding="utf-8", env=env)
            insertion = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(insertion["scheduler"], "insertion")
            self.assertIn("trace", insertion["results"][0])

    def test_total_runtime_includes_main_result_write_and_is_not_a_timestamp(self):
        class TrackedOutput(io.StringIO):
            flushed = False

            def flush(self):
                self.flushed = True
                super().flush()

        for detailed in (False, True):
            with self.subTest(detailed=detailed):
                stream = TrackedOutput()

                def clock():
                    self.assertTrue(stream.flushed)
                    self.assertIn('"dag": "sample"', stream.getvalue())
                    self.assertNotIn('"total_runtime_seconds"', stream.getvalue())
                    return 123.9

                with patch("torchhlsim.simulate.time.perf_counter", side_effect=clock):
                    elapsed = write_summary_json(
                        stream, {"results": [{"dag": "sample"}]}, started_at=100.1, detailed=detailed
                    )
                self.assertEqual(elapsed, 23)
                self.assertEqual(
                    json.loads(stream.getvalue()),
                    {"results": [{"dag": "sample"}], "total_runtime_seconds": 23},
                )

    def test_identical_duplicate_edges_are_merged_before_simulation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "sample.ini")
            path.write_text(EXAMPLE, encoding="utf-8")
            samples, skipped = load_dag_samples(directory)
            self.assertFalse(skipped)
            expected = run_simulation(samples, directory, torch.device("cpu"), 1, True)

            path.write_text(EXAMPLE + "comm 10 20 2\n", encoding="utf-8")
            with self.assertWarnsRegex(UserWarning, "Merged 1 duplicate edges"):
                samples, skipped = load_dag_samples(directory)
            self.assertFalse(skipped)
            self.assertEqual(samples[0]["data"].edge_index.shape[1], 4)
            actual = run_simulation(samples, directory, torch.device("cpu"), 1, True)
            self.assertEqual(actual, expected)

    def test_conflicting_duplicate_edges_are_rejected(self):
        text = EXAMPLE + "comm 10 20 3\n"
        with self.assertRaisesRegex(ValueError, "Inconsistent communication costs for edge 10 -> 20"):
            parse_task_comm_text(text)
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "sample.ini").write_text(text, encoding="utf-8")
            samples, skipped = load_dag_samples(directory)
            self.assertEqual(samples, [])
            self.assertEqual(skipped[0][0], "sample.ini")
            self.assertIn("Inconsistent communication costs for edge 10 -> 20", skipped[0][1])

    def test_progress_reports_batch_completion_and_final_remainder(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "a.ini").write_text(EXAMPLE, encoding="utf-8")
            Path(directory, "b.ini").write_text(EXAMPLE, encoding="utf-8")
            Path(directory, "c.ini").write_text(EXAMPLE, encoding="utf-8")
            samples, skipped = load_dag_samples(directory)
            self.assertFalse(skipped)
            progress = io.StringIO()
            with contextlib.redirect_stderr(progress):
                run_simulation(
                    samples,
                    directory,
                    torch.device("cpu"),
                    batch_size=1,
                    progress_interval=2,
                )

        self.assertEqual(progress.getvalue().splitlines(), ["Progress: 2/3 DAGs", "Progress: 3/3 DAGs"])

    def test_loading_progress_counts_failed_files_and_final_remainder(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "a.ini").write_text(EXAMPLE, encoding="utf-8")
            Path(directory, "b.ini").write_text("task 1 nope\n", encoding="utf-8")
            Path(directory, "c.ini").write_text(EXAMPLE, encoding="utf-8")
            progress = io.StringIO()
            with contextlib.redirect_stderr(progress):
                samples, skipped = load_dag_samples(directory, progress_interval=2)
            self.assertEqual(len(samples), 2)
            self.assertEqual(len(skipped), 1)
            self.assertEqual(
                progress.getvalue().splitlines(),
                ["Loading progress: 2/3 DAGs", "Loading progress: 3/3 DAGs"],
            )
            progress = io.StringIO()
            with contextlib.redirect_stderr(progress):
                samples, skipped = load_dag_samples(directory, limit=1)
            self.assertEqual(len(samples) + len(skipped), 1)
            self.assertEqual(progress.getvalue(), "")
            with self.assertRaisesRegex(ValueError, "progress interval"):
                load_dag_samples(directory, progress_interval=0)

    def test_preparation_progress_counts_samples_across_groups(self):
        data_one, _, _ = parse_task_comm_text("task 1 1\n")
        data_two, _, _ = parse_task_comm_text("task 1 1 2\n")
        samples = [
            {"name": "a", "data": data_one},
            {"name": "b", "data": data_two},
            {"name": "c", "data": data_one},
        ]
        progress = io.StringIO()
        with contextlib.redirect_stderr(progress):
            groups = group_dags_by_shape(samples, progress_interval=2)
        self.assertEqual(len(groups), 2)
        self.assertEqual(progress.getvalue().splitlines(), [
            "Data preparation progress (topological sort and base tensors): 2/3 DAGs",
            "Data preparation progress (topological sort and base tensors): 3/3 DAGs",
        ])
        progress = io.StringIO()
        with contextlib.redirect_stderr(progress):
            group_dags_by_shape(samples)
            group_dags_by_shape([], progress_interval=2)
        self.assertEqual(progress.getvalue(), "")
        with self.assertRaisesRegex(ValueError, "progress interval"):
            group_dags_by_shape(samples, progress_interval=0)

    def test_cli_progress_reports_every_five_thousand_and_final_remainder(self):
        self.assertEqual(PROGRESS_INTERVAL, 5000)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dags = root / "dags"
            dags.mkdir()
            for i in range(5001):
                (dags / f"{i:05}.ini").write_text("task 1 1\n", encoding="utf-8")
            output = root / "result.json"
            command = [
                sys.executable, "simulate.py", "--algorithm", "heft", "--dag-dir", str(dags), "--device", "cpu",
                "--batch-size", "250", "--pipeline-workers", "0", "--output", str(output),
            ]
            env = dict(os.environ, PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="1")
            completed = subprocess.run(
                command, check=True, capture_output=True, text=True, encoding="utf-8", env=env
            )
            self.assertEqual(
                completed.stderr.splitlines(),
                [
                    "Loading progress: 5000/5001 DAGs",
                    "Loading progress: 5001/5001 DAGs",
                    "Data preparation progress (topological sort and base tensors): 5000/5001 DAGs",
                    "Data preparation progress (topological sort and base tensors): 5001/5001 DAGs",
                    "Progress: 5000/5001 DAGs",
                    "Progress: 5001/5001 DAGs",
                ],
            )
            self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["count"], 5001)





    def test_cli_and_invalid_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dags = root / "dags"
            dags.mkdir()
            (dags / "empty_edges.ini").write_text("task 7 2 3\n", encoding="utf-8")
            output = root / "result.json"
            command = [sys.executable, "simulate.py", "--algorithm", "heft", "--dag-dir", str(dags), "--device", "cpu",
                       "--output", str(output), "--detailed", "--pipeline-workers", "0"]
            env = dict(os.environ, PYTHONIOENCODING="utf-8")
            completed = subprocess.run(
                command, check=True, capture_output=True, text=True, encoding="utf-8", env=env
            )
            self.assertIn("Loading progress: 1/1 DAGs", completed.stderr)
            self.assertIn("Data preparation progress (topological sort and base tensors): 1/1 DAGs", completed.stderr)
            self.assertIn("Progress: 1/1 DAGs", completed.stderr)
            for stage in (
                "Prepare input: check output path",
                "Load DAGs: enumerate, read and parse",
                "Validate DAGs: read task IDs and check costs",
                "Prepare data: group DAGs, sort topologically and build tensors",
                "Simulate batches: prediction matrices, scheduling, metrics and results",
                "Write results: JSON file",
            ):
                self.assertIn(f"Started: {stage}", completed.stdout)
                self.assertRegex(completed.stdout, rf"Finished: {re.escape(stage)} \(\d+ s\)")
            self.assertIn("DAGs loaded: 1, skipped: 0", completed.stdout)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["results"][0]["order"], [7])
            (dags / "broken.ini").write_text("task 1 nope\n", encoding="utf-8")
            failure = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", env=env)
            self.assertNotEqual(failure.returncode, 0)
            self.assertIn("broken.ini", failure.stderr)

    def test_invalid_graphs_fail(self):
        for text in (
            "task 1 1\ntask 1 2\n",
            "task 1 1\ntask 2 2\ncomm 1 2 1\ncomm 2 1 1\n",
            "task 1 -1\n",
            "task 1 0\n",
        ):
            with self.subTest(text=text), tempfile.TemporaryDirectory() as directory:
                Path(directory, "bad.ini").write_text(text, encoding="utf-8")
                samples, skipped = load_dag_samples(directory)
                if skipped:
                    self.assertIn("Duplicate task IDs", skipped[0][1])
                else:
                    with self.assertRaises(ValueError):
                        run_simulation(samples, directory, torch.device("cpu"), 1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_cuda_matches_cpu(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "sample.ini").write_text(EXAMPLE, encoding="utf-8")
            samples, skipped = load_dag_samples(directory)
            self.assertFalse(skipped)
            cpu = run_simulation(samples, directory, torch.device("cpu"), 2, True)
            cuda = run_simulation(samples, directory, torch.device("cuda"), 2, True)
        self.assertEqual(cpu["results"], cuda["results"])


if __name__ == "__main__":
    unittest.main()
