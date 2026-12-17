import csv
import json
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

from tools.analyze_results import _ordered_algorithms, analyze_results


class AnalyzeResultsTests(unittest.TestCase):
    def test_preferred_order_keeps_remaining_algorithms_and_rejects_duplicates(self):
        candidates = [{"algorithm": name} for name in ("lookahead", "peft", "heft", "custom")]
        self.assertEqual(
            _ordered_algorithms(candidates, ["LOOKAHEAD", "heft"]),
            ["lookahead", "heft", "peft", "custom"],
        )
        self.assertEqual(_ordered_algorithms(candidates), ["heft", "peft", "lookahead", "custom"])
        with self.assertRaisesRegex(ValueError, "duplicates"):
            _ordered_algorithms(candidates, ["heft", "HEFT"])

    def test_analysis_uses_common_dags_and_writes_charts_and_pairwise_data(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            results_dir = root / "results"
            dag_dir = root / "dags"
            output_dir = root / "analysis"
            results_dir.mkdir()
            dag_dir.mkdir()
            (dag_dir / "manual.ini").write_text(
                "task 1 1 2\ncomm 1 2 3\ntask 2 2 3\ntask 3 3 4\n",
                encoding="utf-8",
            )

            (results_dir / "00_detail.json").write_text(
                '{"results":[{"dag":"ignored.ini","order":[],"tasks":[],"trace":[]}]}',
                encoding="utf-8",
            )
            heft = {
                "scheduler": "insertion",
                "device": "cpu",
                "algorithm": "heft",
                "dag_dir": str(dag_dir),
                "results": [
                    {
                        "dag": "dag_4_sample.ini",
                        "makespan": 10,
                        "slr": 1.1,
                        "speedup": 2,
                        "slack": 1,
                    },
                    {
                        "dag": "manual.ini",
                        "makespan": 20,
                        "slr": 1.2,
                        "speedup": 3,
                        "slack": 2,
                    },
                ],
            }
            peft = {
                "scheduler": "insertion",
                "device": "cpu",
                "algorithm": "peft",
                "dag_dir": str(dag_dir),
                "results": [
                    {
                        "dag": "dag_4_sample.ini",
                        "makespan": 10.0000001,
                        "slr": 1.0,
                        "speedup": 2.2,
                        "slack": 0.8,
                    },
                    {
                        "dag": "manual.ini",
                        "makespan": 19,
                        "slr": 1.1,
                        "speedup": 3.2,
                        "slack": 1.8,
                    },
                    {
                        "dag": "dag_4_extra.ini",
                        "makespan": 9,
                        "slr": 1.0,
                        "speedup": 4,
                        "slack": 1,
                    },
                ],
            }
            (results_dir / "01_heft.json").write_text(json.dumps(heft), encoding="utf-8")
            (results_dir / "02_peft.json").write_text(json.dumps(peft), encoding="utf-8")

            result_dir = analyze_results(results_dir, output_dir=output_dir)

            self.assertEqual(result_dir, output_dir)
            for filename in (
                "mean_slr_by_number_of_tasks.svg",
                "mean_speedup_by_number_of_tasks.svg",
                "mean_slack_by_number_of_tasks.svg",
                "metrics_by_number_of_tasks.csv",
                "pobs_makespan.csv",
            ):
                self.assertTrue((output_dir / filename).is_file(), filename)
            for filename in (
                "mean_slr_by_number_of_tasks.svg",
                "mean_speedup_by_number_of_tasks.svg",
                "mean_slack_by_number_of_tasks.svg",
            ):
                tree = ElementTree.parse(output_dir / filename)
                text = [element.text for element in tree.iter("{http://www.w3.org/2000/svg}text")]
                self.assertIn("Number of tasks", text)
                self.assertTrue(any(label and label.endswith("by Number of tasks") for label in text))

            with (output_dir / "metrics_by_number_of_tasks.csv").open(
                newline="", encoding="utf-8"
            ) as file:
                metric_rows = list(csv.DictReader(file))
            self.assertEqual(
                [(row["number_of_tasks"], row["algorithm"], row["dag_count"]) for row in metric_rows],
                [("3", "HEFT", "1"), ("3", "PEFT", "1"), ("4", "HEFT", "1"), ("4", "PEFT", "1")],
            )

            with (output_dir / "pobs_makespan.csv").open(
                newline="", encoding="utf-8"
            ) as file:
                pobs_rows = list(csv.DictReader(file))
            heft_vs_peft = next(
                row
                for row in pobs_rows
                if row["algorithm"] == "HEFT" and row["compared_with"] == "PEFT"
            )
            self.assertEqual(heft_vs_peft["dag_count"], "2")
            self.assertEqual(heft_vs_peft["better_count"], "0")
            self.assertEqual(heft_vs_peft["worse_count"], "1")
            self.assertEqual(heft_vs_peft["equal_count"], "1")


if __name__ == "__main__":
    unittest.main()
