from contextlib import redirect_stdout
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree

from examples import example_common as benchmark
from examples.example2 import comparison


class NotebookConfigurationTests(unittest.TestCase):
    def test_full_configuration_and_separate_paths(self):
        notebook = json.loads(
            (Path(__file__).parent / "algorithm_comparison.ipynb").read_text(encoding="utf-8")
        )
        source = next(
            "".join(cell["source"]) for cell in notebook["cells"]
            if cell["cell_type"] == "code" and "PILOT =" in "".join(cell["source"])
        )
        with patch("pathlib.Path.cwd", return_value=benchmark.ROOT), \
                patch("torch.cuda.is_available", return_value=True):
            namespace = {}
            exec(compile(source, "notebook configuration", "exec"), namespace)
        runtime_config = json.loads(
            (benchmark.ROOT / "examples" / "example3" / "dag_config.json").read_text(encoding="utf-8")
        )
        comparison_config = json.loads(
            (Path(__file__).parent / "dag_config.json").read_text(encoding="utf-8")
        )
        self.assertEqual(namespace["config"], comparison_config)
        self.assertEqual(runtime_config.pop("graphs_per_combination"), 5)
        self.assertEqual(comparison_config.pop("graphs_per_combination"), 1)
        self.assertEqual(comparison_config["parameters"].pop("tasks"), [10, 20, 30, 40, 100])
        runtime_config["parameters"].pop("tasks")
        self.assertEqual(comparison_config, runtime_config)
        self.assertEqual(comparison_config["seed"], 42)
        configured_tasks = namespace["config"]["parameters"]["tasks"]
        comparison_config["parameters"]["tasks"] = configured_tasks
        self.assertEqual(
            sum(1 for _ in benchmark.dag_generator.batch_items(
                comparison_config["parameters"], 1, comparison_config["mode"]
            )), 25200,
        )
        self.assertEqual(namespace["dataset"], benchmark.ROOT / "examples" / "example2" / "data" / "selected-sizes")
        self.assertEqual(namespace["output_root"], benchmark.ROOT / "examples" / "example2" / "runs")
        self.assertEqual((namespace["DEVICE"], namespace["BATCH_SIZE"], namespace["PIPELINE_WORKERS"]),
                         ("cuda", 4096, 4))

    def test_device_selection_is_reported_and_passed_to_comparison(self):
        notebook = json.loads(
            (Path(__file__).parent / "algorithm_comparison.ipynb").read_text(encoding="utf-8")
        )
        sources = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
        config_source = next(source for source in sources if "PILOT =" in source)
        run_source = next(source for source in sources if "comparison.run_comparison(" in source)
        for available, device in ((True, "cuda"), (False, "cpu")):
            output = io.StringIO()
            with self.subTest(cuda_available=available), \
                    patch("pathlib.Path.cwd", return_value=benchmark.ROOT), \
                    patch("torch.cuda.is_available", return_value=available), \
                    patch.object(comparison, "run_comparison", return_value=benchmark.ROOT / "run") as run, \
                    redirect_stdout(output):
                namespace = {}
                exec(compile(config_source, "notebook configuration", "exec"), namespace)
                exec(compile(run_source, "notebook run", "exec"), namespace)
            self.assertEqual(namespace["DEVICE"], device)
            self.assertEqual(run.call_args.kwargs["device"], device)
            self.assertEqual("CUDA is unavailable" in output.getvalue(), not available)

    def test_notebook_reads_configuration_and_displays_pilot_overrides(self):
        notebook = json.loads(
            (Path(__file__).parent / "algorithm_comparison.ipynb").read_text(encoding="utf-8")
        )
        source = next(
            "".join(cell["source"]) for cell in notebook["cells"]
            if cell["cell_type"] == "code" and "PILOT =" in "".join(cell["source"])
        ).replace("PILOT = False", "PILOT = True")
        config = json.loads((Path(__file__).parent / "dag_config.json").read_text(encoding="utf-8"))
        config["seed"] = 123
        output = io.StringIO()
        with patch("pathlib.Path.cwd", return_value=benchmark.ROOT), \
                patch.object(Path, "read_text", return_value=json.dumps(config)), \
                redirect_stdout(output):
            namespace = {}
            exec(compile(source, "notebook configuration", "exec"), namespace)
        self.assertEqual(namespace["config"]["seed"], 123)
        self.assertEqual(namespace["config"]["graphs_per_combination"], 2)
        self.assertEqual(namespace["config"]["parameters"]["tasks"], [10, 20])
        self.assertIn('"seed": 123', output.getvalue())
        self.assertIn('"graphs_per_combination": 2', output.getvalue())
        self.assertEqual(namespace["dataset"], Path(__file__).parent / "data" / "pilot")


class ComparisonTests(unittest.TestCase):
    def test_rejects_invalid_pipeline_worker_count(self):
        for value in (-1, True):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "non-negative"):
                comparison.run_comparison("unused", {}, "unused", workers=value)

    def test_zero_workers_disables_pipeline(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset"
            dataset.mkdir()
            (dataset / "dag.ini").write_text("", encoding="utf-8")
            manifest = {"count": 1, "dataset_sha256": "test-digest"}
            commands = []

            def fake_timed(command, log, env=None):
                if Path(command[1]).name == "simulate.py":
                    commands.append(command)
                    algorithm = command[command.index("--algorithm") + 1]
                    output = Path(command[command.index("--output") + 1])
                    output.write_text(json.dumps({
                        "algorithm": algorithm, "scheduler": "insertion", "device": "cpu",
                        "count": 1, "results": [{"dag": "dag.ini"}],
                    }), encoding="utf-8")
                return 1.0

            with patch.object(benchmark, "prepare_dataset", return_value=manifest), \
                    patch.object(benchmark, "timed_command", side_effect=fake_timed), \
                    patch.object(benchmark, "git_provenance", return_value=(None, None)), \
                    patch.object(comparison.os.path, "relpath", return_value="dataset"), \
                    redirect_stdout(io.StringIO()):
                run_dir = comparison.run_comparison(dataset, {}, root / "runs", workers=0, device="cpu")
            self.assertEqual(len(commands), 6)
            self.assertTrue(all(command[command.index("--pipeline-workers") + 1] == "0"
                                for command in commands))
            summary = json.loads((run_dir / "comparison.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["pipeline_workers"], 0)
            self.assertIsNone(summary["torchhlsim_revision"])
            self.assertIsNone(summary["tracked_worktree_dirty"])

    def test_runs_six_algorithms_and_analyzes_matching_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset"
            dataset.mkdir()
            names = ("dag_10_test.ini", "dag_20_test.ini")
            for name in names:
                (dataset / name).write_text("", encoding="utf-8")
            manifest = {"count": 2, "dataset_sha256": "test-digest"}
            calls = []
            real_timed = benchmark.timed_command
            output_text = io.StringIO()

            def fake_timed(command, log, env=None):
                if Path(command[1]).name != "simulate.py":
                    return real_timed(command, log, env=env)
                algorithm = command[command.index("--algorithm") + 1]
                calls.append(algorithm)
                if algorithm == "lookahead":
                    self.assertIn("Running LOOKAHEAD... This algorithm can take substantially longer", output_text.getvalue())
                self.assertEqual(command[command.index("--device") + 1], "cuda")
                self.assertEqual(command[command.index("--batch-size") + 1], "4096")
                self.assertEqual(command[command.index("--pipeline-workers") + 1], "4")
                self.assertNotIn("--pipeline", command)
                output = Path(command[command.index("--output") + 1])
                output.write_text(json.dumps({
                    "algorithm": algorithm, "scheduler": "insertion", "device": "cuda",
                    "count": len(names), "results": [
                        {"dag": name, "makespan": 10, "slr": 1, "speedup": 2, "slack": 3}
                        for name in names
                    ],
                }), encoding="utf-8")
                return 1.0

            with patch.object(benchmark, "prepare_dataset", return_value=manifest) as prepare, \
                    patch.object(benchmark, "timed_command", side_effect=fake_timed), \
                    patch.object(benchmark, "git_provenance", return_value=("a" * 40, False)), \
                    patch.object(comparison.os.path, "relpath", return_value="dataset"), \
                    patch("torch.cuda.is_available", return_value=True), \
                    patch("torch.cuda.get_device_name", return_value="test GPU"), \
                    redirect_stdout(output_text):
                run_dir = comparison.run_comparison(dataset, {}, root / "runs")

            expected_order = ["heft", "cpop", "lookahead", "peft", "ppts", "ippts"]
            self.assertEqual(calls, expected_order)
            self.assertEqual(prepare.call_count, 2)
            summary = json.loads((run_dir / "comparison.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["example_common_sha256"], benchmark.file_hash(Path(benchmark.__file__)))
            self.assertEqual(summary["algorithms"], expected_order)
            self.assertEqual(summary["dataset_sha256"], manifest["dataset_sha256"])
            self.assertEqual(summary["batch_size"], 4096)
            self.assertEqual(summary["torchhlsim_revision"], "a" * 40)
            self.assertIs(summary["tracked_worktree_dirty"], False)
            self.assertEqual(len(summary["records"]), 6)
            analysis = run_dir / "analysis"
            for metric in ("slr", "speedup", "slack"):
                self.assertTrue((analysis / f"mean_{metric}_by_number_of_tasks.svg").is_file())
            with (analysis / "pobs_makespan.csv").open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 30)
            self.assertTrue(all(row["equal_count"] == "2" for row in rows))
            display_order = ["HEFT", "CPOP", "Lookahead", "PEFT", "PPTS", "IPPTS"]
            self.assertEqual([row["algorithm"] for row in rows[::5]], display_order)
            self.assertEqual([row["compared_with"] for row in rows[:5]], display_order[1:])
            chart = ElementTree.parse(analysis / "mean_slr_by_number_of_tasks.svg")
            labels = [element.text for element in chart.iter("{http://www.w3.org/2000/svg}text")]
            self.assertEqual([label for label in labels if label in display_order], display_order)

    def test_rejects_mismatched_algorithm_or_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            result = {
                "algorithm": "peft", "scheduler": "insertion", "device": "cuda", "count": 1,
                "results": [{"dag": "one.ini"}],
            }
            path.write_text(json.dumps(result), encoding="utf-8")
            benchmark.verify_result(
                path, "torchhlsim", {"one.ini"}, expected_algorithm="peft",
                expected_device="cuda", expected_scheduler="insertion",
            )
            with self.assertRaisesRegex(ValueError, "metadata"):
                benchmark.verify_result(path, "torchhlsim", {"one.ini"}, expected_algorithm="heft")
            with self.assertRaisesRegex(ValueError, "metadata"):
                benchmark.verify_result(
                    path, "torchhlsim", {"one.ini"}, expected_algorithm="peft", expected_device="cpu",
                )
            with self.assertRaisesRegex(ValueError, "Missing, duplicate, or unexpected"):
                benchmark.verify_result(path, "torchhlsim", {"other.ini"}, expected_algorithm="peft")


if __name__ == "__main__":
    unittest.main()
