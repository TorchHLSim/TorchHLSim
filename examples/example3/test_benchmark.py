import copy
from contextlib import redirect_stdout
import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from examples import example_common
from examples.example3 import benchmark


def small_config():
    config = json.loads((Path(__file__).parent / "dag_config.json").read_text(encoding="utf-8"))
    config["parameters"] = {key: values[:1] for key, values in config["parameters"].items()}
    config["graphs_per_combination"] = 2
    return config


class NotebookConfigurationTests(unittest.TestCase):
    def test_device_selection_is_reported_and_passed_to_benchmark(self):
        notebook = json.loads(
            (Path(__file__).parent / "runtime_benchmark.ipynb").read_text(encoding="utf-8")
        )
        sources = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
        config_source = next(source for source in sources if "SAGA_WORKERS =" in source)
        run_source = next(source for source in sources if "benchmark.run_benchmark(" in source)
        for available, devices in ((True, ("cpu", "cuda")), (False, ("cpu",))):
            output = io.StringIO()
            with self.subTest(cuda_available=available), \
                    patch("pathlib.Path.cwd", return_value=benchmark.ROOT), \
                    patch("torch.cuda.is_available", return_value=available), \
                    patch("os.cpu_count", return_value=8), \
                    patch.object(benchmark, "run_benchmark", return_value=benchmark.ROOT / "run") as run, \
                    redirect_stdout(output):
                namespace = {}
                exec(compile(config_source, "notebook configuration", "exec"), namespace)
                exec(compile(run_source, "notebook run", "exec"), namespace)
            self.assertEqual(namespace["DEVICES"], devices)
            self.assertEqual(run.call_args.kwargs["devices"], devices)
            self.assertEqual("skipping CUDA measurements" in output.getvalue(), not available)

    def test_saga_workers_follow_cpu_count_and_require_known_count(self):
        notebook = json.loads(
            (Path(__file__).parent / "runtime_benchmark.ipynb").read_text(encoding="utf-8")
        )
        source = next(
            "".join(cell["source"]) for cell in notebook["cells"]
            if cell["cell_type"] == "code" and "SAGA_WORKERS =" in "".join(cell["source"])
        )
        with patch("pathlib.Path.cwd", return_value=benchmark.ROOT), \
                patch("os.cpu_count", return_value=8), redirect_stdout(io.StringIO()):
            namespace = {}
            exec(compile(source, "notebook configuration", "exec"), namespace)
        self.assertEqual(namespace["SAGA_WORKERS"], 8)
        self.assertEqual(namespace["batch_sizes"], [1024, 2048, 4096])
        self.assertEqual(namespace["config"], json.loads(
            (Path(__file__).parent / "dag_config.json").read_text(encoding="utf-8")
        ))
        self.assertEqual(namespace["dataset"], Path(__file__).parent / "data" / "full")
        with patch("pathlib.Path.cwd", return_value=benchmark.ROOT), \
                patch("os.cpu_count", return_value=None), \
                self.assertRaisesRegex(RuntimeError, "set SAGA_WORKERS manually"):
            exec(compile(source, "notebook configuration", "exec"), {})

    def test_notebook_reads_configuration_and_displays_pilot_overrides(self):
        notebook = json.loads(
            (Path(__file__).parent / "runtime_benchmark.ipynb").read_text(encoding="utf-8")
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
                patch("os.cpu_count", return_value=8), redirect_stdout(output):
            namespace = {}
            exec(compile(source, "notebook configuration", "exec"), namespace)
        self.assertEqual(namespace["config"]["seed"], 123)
        self.assertEqual(namespace["config"]["graphs_per_combination"], 2)
        self.assertEqual(namespace["config"]["parameters"]["tasks"], [10, 20])
        self.assertIn('"seed": 123', output.getvalue())
        self.assertIn('"graphs_per_combination": 2', output.getvalue())
        self.assertEqual(namespace["dataset"], Path(__file__).parent / "data" / "pilot")


class DatasetTests(unittest.TestCase):
    def test_generate_reuse_and_detect_changed_file(self):
        config = small_config()
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "dataset"
            first = benchmark.prepare_dataset(dataset, config)
            self.assertEqual(first["count"], 2)
            self.assertEqual(benchmark.prepare_dataset(dataset, config), first)
            dag = next(dataset.glob("*.ini"))
            dag.write_text(dag.read_text(encoding="utf-8") + "// changed\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "content does not match"):
                benchmark.prepare_dataset(dataset, config)

    def test_reject_incomplete_or_extra_and_changed_configuration(self):
        config = small_config()
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "dataset"
            dataset.mkdir()
            with self.assertRaisesRegex(FileExistsError, "without a completed manifest"):
                benchmark.prepare_dataset(dataset, config)
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "dataset"
            benchmark.prepare_dataset(dataset, config)
            changed = copy.deepcopy(config)
            changed["seed"] += 1
            with self.assertRaisesRegex(ValueError, "configuration"):
                benchmark.prepare_dataset(dataset, changed)
            (dataset / "extra.ini").write_text("extra", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "file names differ"):
                benchmark.prepare_dataset(dataset, config)

    def test_requires_fixed_seed(self):
        config = small_config()
        config["seed"] = None
        with self.assertRaisesRegex(ValueError, "fixed integer"):
            benchmark.provenance(config)


class GitProvenanceTests(unittest.TestCase):
    def test_archive_inside_other_repository_does_not_inherit_its_revision(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            subprocess.run(
                ["git", "-C", str(root), "-c", "user.name=Test", "-c",
                 "user.email=test@example.com", "commit", "-q", "--allow-empty", "-m", "test"],
                check=True,
            )
            archive = root / "archive"
            archive.mkdir()
            output = io.StringIO()
            with patch.object(example_common, "ROOT", archive), redirect_stdout(output):
                self.assertEqual(example_common.git_provenance(), (None, None))
            self.assertIn("Git", output.getvalue())
            self.assertIn("unknown", output.getvalue())

    def test_repository_and_linked_worktree_report_revision_and_dirty_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "repo"
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            tracked = root / "tracked.txt"
            tracked.write_text("original\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(root), "add", "tracked.txt"], check=True)
            subprocess.run(
                ["git", "-C", str(root), "-c", "user.name=Test", "-c",
                 "user.email=test@example.com", "commit", "-q", "-m", "test"],
                check=True,
            )
            revision = subprocess.run(
                ["git", "-C", str(root), "rev-parse", "HEAD"],
                check=True, capture_output=True, text=True,
            ).stdout.strip()
            worktree = Path(directory) / "worktree"
            subprocess.run(
                ["git", "-C", str(root), "worktree", "add", "-q", "--detach", str(worktree)],
                check=True,
            )
            self.assertTrue((worktree / ".git").is_file())
            for path in (root, worktree):
                with self.subTest(path=path), patch.object(example_common, "ROOT", path):
                    self.assertEqual(example_common.git_provenance(), (revision, False))
                    (path / "tracked.txt").write_text("modified\n", encoding="utf-8")
                    self.assertEqual(example_common.git_provenance(), (revision, True))

    def test_corrupt_git_metadata_is_not_treated_as_an_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".git").mkdir()
            with patch.object(example_common, "ROOT", root), \
                    self.assertRaisesRegex(RuntimeError, "Git provenance failed:"):
                example_common.git_provenance()

    def test_missing_git_in_checkout_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".git").mkdir()
            with patch.object(example_common, "ROOT", root), \
                    patch.object(example_common.subprocess, "run", side_effect=FileNotFoundError("git")), \
                    self.assertRaisesRegex(FileNotFoundError, "git"):
                example_common.git_provenance()


class ResultTests(unittest.TestCase):
    def test_zero_workers_disables_pipeline_in_recorded_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset"
            benchmark.prepare_dataset(dataset, small_config())
            names = sorted(path.name for path in dataset.glob("*.ini"))
            commands = []

            def fake_timed(command, log, env=None):
                output = Path(command[command.index("--output") + 1])
                if output.suffix == ".csv":
                    output.write_text("file\n" + "".join(name + "\n" for name in names), encoding="utf-8")
                else:
                    commands.append(command)
                    output.write_text(json.dumps({
                        "algorithm": "heft", "count": len(names),
                        "results": [{"dag": name} for name in names],
                    }), encoding="utf-8")
                return 1.0

            actual_run = subprocess.run

            def fake_run(command, **kwargs):
                if command[0] == "saga-python":
                    return subprocess.CompletedProcess(command, 0, stdout="test Python")
                return actual_run(command, **kwargs)

            with patch.object(benchmark, "saga_python", return_value=Path("saga-python")), \
                    patch.object(benchmark, "timed_command", side_effect=fake_timed), \
                    patch.object(example_common, "git_provenance", return_value=(None, None)), \
                    patch.object(benchmark.os.path, "relpath", return_value="dataset"), \
                    patch.object(benchmark.subprocess, "run", side_effect=fake_run):
                run_dir = benchmark.run_benchmark(
                    dataset, root / "runs", [4], repetitions=1, workers=0, devices=("cpu",)
                )
            self.assertEqual(len(commands), 1)
            self.assertEqual(commands[0][commands[0].index("--pipeline-workers") + 1], "0")
            summary = json.loads((run_dir / "timings.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["workers"], 0)
            self.assertFalse(summary["pipeline"])
            self.assertIsNone(summary["torchhlsim_revision"])
            self.assertIsNone(summary["tracked_worktree_dirty"])
            self.assertEqual(summary["devices"], ["cpu"])
            self.assertEqual([(record["system"], record["device"]) for record in summary["records"]],
                             [("torchhlsim", "cpu"), ("saga", "cpu")])

            with patch("matplotlib.figure.Figure.savefig"):
                figure = benchmark.plot_benchmark(run_dir)
            self.assertEqual(len(figure.axes[0].patches), 1)
            self.assertCountEqual(
                [text.get_text() for text in figure.axes[0].get_legend().get_texts()],
                ["TorchHLSim CPU", "SAGA HEFT (CPU)"],
            )
            import matplotlib.pyplot as plt
            plt.close(figure)

    def test_saga_environment_is_prepared_before_use(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "saga"
            python = cache / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

            def prepare():
                self.assertFalse(cache.exists())
                python.parent.mkdir(parents=True)
                python.touch()

            with patch.object(benchmark.saga_run, "CACHE_DIR", cache), \
                    patch.object(benchmark.saga_run, "prepare_saga", side_effect=prepare) as prepare_saga, \
                    patch.object(benchmark.subprocess, "run") as run:
                self.assertEqual(benchmark.saga_python(), python)
            prepare_saga.assert_called_once_with()
            run.assert_called_once_with([str(python), "-c", "import saga"], check=True)

    def test_saga_environment_preparation_failure_is_reported(self):
        with patch.object(benchmark.saga_run, "prepare_saga", side_effect=RuntimeError("setup failed")):
            with self.assertRaisesRegex(RuntimeError, "setup failed"):
                benchmark.saga_python()

    def test_validates_result_names_and_count(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.json"
            output.write_text(json.dumps({
                "algorithm": "heft",
                "count": 2,
                "results": [{"dag": "one.ini"}, {"dag": "two.ini"}],
            }), encoding="utf-8")
            benchmark.verify_result(output, "torchhlsim", {"one.ini", "two.ini"})
            with self.assertRaisesRegex(ValueError, "Missing, duplicate, or unexpected"):
                benchmark.verify_result(output, "torchhlsim", {"one.ini", "other.ini"})
            output.write_text(json.dumps({
                "algorithm": "heft",
                "count": 2,
                "results": [{"dag": "one.ini"}, {"dag": "one.ini"}],
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Missing, duplicate, or unexpected"):
                benchmark.verify_result(output, "torchhlsim", {"one.ini", "two.ini"})

    def test_records_three_runs_and_rotates_order(self):
        config = small_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset"
            benchmark.prepare_dataset(dataset, config)
            names = sorted(path.name for path in dataset.glob("*.ini"))
            calls = []

            def fake_timed(command, log, env=None):
                calls.append(log.stem)
                self.assertEqual(env["PYTHONIOENCODING"], "utf-8")
                output = Path(command[command.index("--output") + 1])
                if output.suffix == ".csv":
                    self.assertEqual(command[command.index("--workers") + 1], "14")
                    output.write_text("file\n" + "".join(name + "\n" for name in names), encoding="utf-8")
                else:
                    self.assertEqual(command[command.index("--pipeline-workers") + 1], "4")
                    self.assertNotIn("--pipeline", command)
                    output.write_text(json.dumps({
                        "algorithm": "heft", "count": len(names),
                        "results": [{"dag": name} for name in names],
                    }), encoding="utf-8")
                return float(len(calls))

            actual_run = subprocess.run

            def fake_run(command, **kwargs):
                if command[0] == "saga-python":
                    return subprocess.CompletedProcess(command, 0, stdout="test Python")
                return actual_run(command, **kwargs)

            with patch.object(benchmark, "saga_python", return_value=Path("saga-python")), \
                    patch.object(benchmark, "timed_command", side_effect=fake_timed), \
                    patch.object(example_common, "git_provenance", return_value=("a" * 40, False)), \
                    patch.object(benchmark.os.path, "relpath", return_value="dataset"), \
                    patch.object(benchmark.subprocess, "run", side_effect=fake_run), \
                    patch("torch.cuda.is_available", return_value=True), \
                    patch("torch.cuda.get_device_name", return_value="test GPU"):
                run_dir = benchmark.run_benchmark(dataset, root / "runs", [4], repetitions=3, saga_workers=14)
            summary = json.loads((run_dir / "timings.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["example_common_sha256"], example_common.file_hash(Path(example_common.__file__)))
            self.assertEqual(summary["torchhlsim_revision"], "a" * 40)
            self.assertIs(summary["tracked_worktree_dirty"], False)
            self.assertEqual((summary["workers"], summary["saga_workers"]), (4, 14))
            self.assertEqual(len(summary["records"]), 9)
            self.assertEqual(len((run_dir / "timings.partial.jsonl").read_text(encoding="utf-8").splitlines()), 9)
            self.assertTrue(calls[0].startswith("torchhlsim-cpu"))
            self.assertTrue(calls[3].startswith("torchhlsim-cuda"))
            self.assertTrue(calls[6].startswith("saga"))

    def test_rejects_invalid_saga_worker_count(self):
        for value in (0, -1, True):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "worker counts"):
                benchmark.run_benchmark("unused", "unused", [4], saga_workers=value)

    def test_rejects_invalid_pipeline_worker_count(self):
        for value in (-1, True):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "non-negative"):
                benchmark.run_benchmark("unused", "unused", [4], workers=value)

    def test_plot_exports_three_formats_and_uses_medians(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = [
                {"system": system, "device": device, "batch_size": batch, "seconds": seconds}
                for system, device, batch, values in (
                    ("torchhlsim", "cpu", 4, (7, 3, 5)),
                    ("torchhlsim", "cuda", 4, (4, 2, 3)),
                    ("saga", "cpu", None, (10, 12, 11)),
                )
                for seconds in values
            ]
            (root / "timings.json").write_text(json.dumps({
                "batch_sizes": [4], "devices": ["cpu", "cuda"],
                "repetitions": 3, "records": records,
            }), encoding="utf-8")
            figure = benchmark.plot_benchmark(root)
            self.assertEqual([patch.get_height() for patch in figure.axes[0].patches], [5, 3])
            self.assertEqual(figure.axes[0].lines[0].get_ydata()[0], 11)
            self.assertEqual(figure.axes[0].get_yscale(), "linear")
            self.assertEqual(figure.axes[0].get_ylim()[0], 0)
            self.assertGreater(figure.axes[0].get_ylim()[1], 11)
            for suffix in ("svg", "pdf", "png"):
                self.assertGreater((root / f"runtime.{suffix}").stat().st_size, 0)
            from PIL import Image
            with Image.open(root / "runtime.png") as image:
                self.assertEqual(image.size, (9600, 5760))
                self.assertAlmostEqual(image.info["dpi"][0], 1200, delta=0.1)
                self.assertAlmostEqual(image.info["dpi"][1], 1200, delta=0.1)
            import matplotlib.pyplot as plt
            plt.close(figure)

    def test_plot_single_run_shows_times_without_repetition_markers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "timings.json").write_text(json.dumps({
                "batch_sizes": [512], "devices": ["cpu", "cuda"], "repetitions": 1,
                "records": [
                    {"system": "torchhlsim", "device": "cpu", "batch_size": 512, "seconds": 200},
                    {"system": "torchhlsim", "device": "cuda", "batch_size": 512, "seconds": 160},
                    {"system": "saga", "device": "cpu", "batch_size": None, "seconds": 170},
                ],
            }), encoding="utf-8")
            with patch("matplotlib.figure.Figure.savefig"):
                figure = benchmark.plot_benchmark(root)
            self.assertEqual([bar.get_height() for bar in figure.axes[0].patches], [200, 160])
            self.assertEqual(figure.axes[0].lines[0].get_ydata()[0], 170)
            self.assertEqual(len(figure.axes[0].collections), 0)
            self.assertEqual(figure.axes[0].get_yscale(), "linear")
            self.assertEqual(figure.axes[0].get_ylim()[0], 0)
            import matplotlib.pyplot as plt
            plt.close(figure)

if __name__ == "__main__":
    unittest.main()
