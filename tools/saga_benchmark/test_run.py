import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run


class PrepareSagaTests(unittest.TestCase):
    def test_missing_checkout_clones_pinned_revision_before_sync(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "cache" / run.SAGA_REVISION
            with patch.object(run, "CACHE_DIR", cache), patch.object(run, "run_command") as command:
                command.side_effect = [
                    subprocess.CompletedProcess([], 0),
                    subprocess.CompletedProcess([], 0),
                    subprocess.CompletedProcess([], 0, stdout=run.SAGA_REVISION + "\n"),
                    subprocess.CompletedProcess([], 0, stdout=""),
                    subprocess.CompletedProcess([], 0),
                ]
                run.prepare_saga()
            commands = [call.args[0] for call in command.call_args_list]
            self.assertEqual(commands[0], ["git", "clone", "--no-checkout", run.SAGA_URL, str(cache)])
            self.assertEqual(commands[1], ["git", "-C", str(cache), "checkout", "--detach", run.SAGA_REVISION])
            self.assertEqual(commands[4][:2], ["uv", "sync"])
            self.assertIn("--frozen", commands[4])

    def test_existing_checkout_requires_pinned_clean_revision(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            with patch.object(run, "CACHE_DIR", cache), patch.object(run, "run_command") as command:
                command.side_effect = [
                    subprocess.CompletedProcess([], 0, stdout="wrong\n"),
                ]
                with self.assertRaisesRegex(RuntimeError, "expected"):
                    run.prepare_saga()
                self.assertEqual(command.call_count, 1)

            with patch.object(run, "CACHE_DIR", cache), patch.object(run, "run_command") as command:
                command.side_effect = [
                    subprocess.CompletedProcess([], 0, stdout=run.SAGA_REVISION + "\n"),
                    subprocess.CompletedProcess([], 0, stdout="?? unexpected.py\n"),
                ]
                with self.assertRaisesRegex(RuntimeError, "untracked"):
                    run.prepare_saga()
                self.assertEqual(command.call_count, 2)

    def test_clean_checkout_uses_frozen_dependencies(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(run, "CACHE_DIR", Path(directory)), patch.object(run, "run_command") as command:
                command.side_effect = [
                    subprocess.CompletedProcess([], 0, stdout=run.SAGA_REVISION + "\n"),
                    subprocess.CompletedProcess([], 0, stdout=""),
                    subprocess.CompletedProcess([], 0),
                ]
                run.prepare_saga()
                sync = command.call_args_list[-1].args[0]
                self.assertEqual(sync[:2], ["uv", "sync"])
                self.assertIn("--frozen", sync)
                self.assertEqual(sync[-2:], ["--python", "3.12"])

    def test_launcher_sets_hash_seed_and_passes_options(self):
        with patch.object(run.sys, "argv", ["run.py", "--dataset", "dags", "--output", "out.csv"]), \
                patch.object(run, "prepare_saga"), patch.object(run, "run_command") as command:
            run.main()
            args = command.call_args.args[0]
            self.assertEqual(args[-4:], ["--dataset", "dags", "--output", "out.csv"])
            self.assertEqual(command.call_args.kwargs["env"]["PYTHONHASHSEED"], "0")


if __name__ == "__main__":
    unittest.main()
