import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from dag_generator import batch_items, generate, generate_application, write_task_comm
from workflows import make_topology, task_count


class GeneratorTests(unittest.TestCase):
    def parameters(self):
        return dict(tasks=100, processors=8, fat=0.5, density=0.5,
                    regular=0.9, jump=1, beta=1, ccr=0.5, seed=42)

    def test_graph_invariants_and_ccr(self):
        for seed in range(10):
            params = self.parameters()
            params["seed"] = seed
            graph = generate(**params)
            self.assertEqual(len(graph.costs), 100)
            self.assertTrue(all(len(row) == 8 and min(row) >= 0 for row in graph.costs))
            children = set()
            level_of = {node: index for index, level in enumerate(graph.levels) for node in level}
            pairs = set()
            for source, target, cost in graph.edges:
                self.assertLess(source, target)
                self.assertGreaterEqual(cost, 0)
                self.assertNotIn((source, target), pairs)
                pairs.add((source, target))
                children.add(target)
                self.assertEqual(level_of[target] - level_of[source], 1)
            self.assertEqual(children, set(range(1, 101)) - set(graph.levels[0]))
            total_comm = sum(cost for _, _, cost in graph.edges)
            self.assertLessEqual(abs(total_comm - Fraction(1, 2) * graph.computation_sum),
                                 Fraction(1, 2))
            self.assertEqual(graph.actual_ccr, total_comm / graph.computation_sum)

    def test_seed_and_task_comm_format(self):
        graph = generate(**self.parameters())
        self.assertEqual(graph, generate(**self.parameters()))
        output = io.StringIO()
        write_task_comm(graph, output)
        lines = output.getvalue().splitlines()
        self.assertEqual(len(lines), 100 + len(graph.edges))
        self.assertTrue(all(line.startswith("task\t") and len(line.split("\t")) == 10
                            for line in lines[:100]))
        self.assertTrue(all(line.startswith("comm\t") and len(line.split("\t")) == 4
                            for line in lines[100:]))

    def test_zero_ccr_and_zero_density(self):
        params = self.parameters()
        params.update(tasks=20, processors=1, density=0, beta=2, ccr=0)
        graph = generate(**params)
        self.assertTrue(all(cost == 0 for _, _, cost in graph.edges))
        self.assertEqual(len(graph.edges), 20 - len(graph.levels[0]))
        self.assertEqual(graph.actual_ccr, 0)

    def test_jump_limits_edges(self):
        params = self.parameters()
        params.update(jump=3, seed=2)
        graph = generate(**params)
        level_of = {node: index for index, level in enumerate(graph.levels) for node in level}
        distances = [level_of[child] - level_of[parent] for parent, child, _ in graph.edges]
        self.assertTrue(all(1 <= distance <= 3 for distance in distances))
        self.assertTrue(any(distance > 1 for distance in distances))

    def test_density_changes_edges_without_out_degree_cap(self):
        params = dict(tasks=100, processors=4, fat=1, regular=1, seed=42)
        sparse = generate(**params, density=0)
        dense = generate(**params, density=1)
        self.assertGreater(len(dense.edges), len(sparse.edges))
        degrees = [0] * 101
        for parent, _, _ in dense.edges:
            degrees[parent] += 1
        self.assertGreater(max(degrees), 5)

    def test_fat_controls_ideal_width_and_no_edge_error(self):
        graph = generate(tasks=100, processors=4, fat=0.8, regular=1, seed=42)
        self.assertTrue(all(len(level) == 8 for level in graph.levels[:-1]))
        with self.assertRaisesRegex(ValueError, "no edges"):
            generate(tasks=10, processors=4, fat=10, regular=1, ccr=1, seed=42)
        graph = generate(tasks=10, processors=4, fat=10, regular=1, ccr=0, seed=42)
        self.assertEqual(graph.edges, ())
        self.assertEqual(graph.actual_ccr, 0)

    def test_paper_ccr_values(self):
        for ccr in (0.1, 0.5, 1, 5, 10):
            with self.subTest(ccr=ccr):
                params = self.parameters()
                params.update(ccr=ccr, beta=2, processors=4)
                graph = generate(**params)
                target = Fraction(str(ccr)) * graph.computation_sum
                self.assertLessEqual(abs(sum(edge[2] for edge in graph.edges) - target),
                                     Fraction(1, 2))

    def batch_config(self):
        return {
            "parameters": {
                "tasks": [20, 30], "processors": [3], "fat": [0.5],
                "density": [0.5], "regular": [0.9], "jump": [1],
                "beta": [1], "ccr": [0.5, 1], "average_cost": [10],
            },
            "graphs_per_combination": 2,
            "seed": 42,
        }

    def run_batch(self, directory, config, output):
        script = Path(__file__).resolve().parent.parent / "dag_generator.py"
        script_copy = Path(directory) / "dag_generator.py"
        shutil.copy2(script, script_copy)
        shutil.copy2(script.with_name("workflows.py"), Path(directory) / "workflows.py")
        (Path(directory) / "dag_config.json").write_text(json.dumps(config), encoding="utf-8")
        return subprocess.run([sys.executable, str(script_copy), "--output", str(output)],
                              capture_output=True, text=True)

    def read_batch_graph(self, path):
        lines = path.read_text(encoding="utf-8").splitlines()
        header = {}
        while lines and lines[0].startswith("// "):
            key, value = lines.pop(0)[3:].split(": ", 1)
            header[key] = json.loads(value)
        return header, "\n".join(lines) + "\n"

    def test_batch_combinations_reproducibility_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "first"
            second_output = Path(directory) / "second"
            config = self.batch_config()
            first = self.run_batch(directory, config, output)
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertIn("8/8", first.stderr)
            files = sorted(output.iterdir())
            self.assertEqual(len(files), 8)
            self.assertTrue(all(path.suffix == ".ini" for path in files))
            records = [(path, *self.read_batch_graph(path)) for path in files]
            self.assertEqual(len(records), 8)
            self.assertEqual({(r["parameters"]["tasks"], r["parameters"]["ccr"])
                              for _, r, _ in records},
                             {(20, 0.5), (20, 1), (30, 0.5), (30, 1)})
            self.assertEqual(len({r["graph_seed"] for _, r, _ in records}), 8)
            self.assertEqual(records[0][0].name, "dag_20_0.5_1_1_0.9_0.5_0.5_3_1.ini")
            self.assertEqual(records[1][0].name, "dag_20_0.5_1_1_0.9_0.5_0.5_3_2.ini")
            first = records[0][1]
            second = records[1][1]
            first_graph = generate(**first["parameters"], seed=first["graph_seed"])
            second_graph = generate(**second["parameters"], seed=second["graph_seed"])
            self.assertNotEqual({(u, v) for u, v, _ in first_graph.edges},
                                {(u, v) for u, v, _ in second_graph.edges})
            for path, record, body in records:
                self.assertEqual(record["batch_seed"], 42)
                self.assertEqual(record["average_cost_parameter"], 10)
                self.assertEqual(len(record["generator_sha256"]), 64)
                self.assertIn("python_version", record)
                graph = generate(**record["parameters"], seed=record["graph_seed"])
                expected = io.StringIO()
                write_task_comm(graph, expected)
                self.assertEqual(body, expected.getvalue())
                self.assertEqual(record["ccr_actual"], float(graph.actual_ccr))
            second = self.run_batch(directory, config, second_output)
            self.assertEqual(second.returncode, 0, second.stderr)
            for path, _, _ in records:
                self.assertEqual(path.read_bytes(), (second_output / path.name).read_bytes())
            again = self.run_batch(directory, config, output)
            self.assertNotEqual(again.returncode, 0)
            self.assertIn("already exists", again.stderr)
            for path, _, _ in records:
                self.assertEqual(path.read_bytes(), (second_output / path.name).read_bytes())

    def test_batch_invalid_config_and_existing_graph(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            config = self.batch_config()
            config["parameters"]["beta"] = [1, 3]
            result = self.run_batch(directory, config, output)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("beta", result.stderr)
            self.assertFalse(output.exists())

            config = self.batch_config()
            config["parameters"]["ccr"] = [1, 1.0]
            result = self.run_batch(directory, config, output)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("duplicate", result.stderr)
            self.assertFalse(output.exists())

            config = self.batch_config()
            output.mkdir()
            existing = output / "dag_20_1_1_1_0.9_0.5_0.5_3_1.ini"
            existing.write_text("keep", encoding="utf-8")
            result = self.run_batch(directory, config, output)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("already exists", result.stderr)
            self.assertEqual(existing.read_text(encoding="utf-8"), "keep")
            self.assertEqual(list(output.iterdir()), [existing])

    def test_batch_generated_seed_and_generation_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            config = self.batch_config()
            config["seed"] = None
            result = self.run_batch(directory, config, output)
            self.assertEqual(result.returncode, 0, result.stderr)
            files = sorted(output.iterdir())
            header, _ = self.read_batch_graph(files[0])
            self.assertIsInstance(header["batch_seed"], int)
            config["seed"] = header["batch_seed"]
            replay = Path(directory) / "replay"
            result = self.run_batch(directory, config, replay)
            self.assertEqual(result.returncode, 0, result.stderr)
            for path in files:
                self.assertEqual(path.read_bytes(), (replay / path.name).read_bytes())

            config["parameters"]["fat"] = [100]
            failed = Path(directory) / "failed"
            result = self.run_batch(directory, config, failed)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("no edges", result.stderr)
            self.assertIn("seed=", result.stderr)
            self.assertIn("Partial output", result.stderr)

    def test_old_naming_without_repetition(self):
        config = self.batch_config()
        config["parameters"].update(tasks=[100], processors=[16], ccr=[0.1],
                                    beta=[0.1], regular=[0.2], fat=[0.1],
                                    density=[0.2], average_cost=[None, 10])
        names = [name for name, _ in batch_items(config["parameters"],
                                                  repeats=1)]
        self.assertEqual(names, ["dag_100_0.1_0.1_1_0.2_0.1_0.2_16_avgrandom.ini",
                                 "dag_100_0.1_0.1_1_0.2_0.1_0.2_16_avg10.ini"])
        config["parameters"]["average_cost"] = [50]
        self.assertEqual(next(batch_items(config["parameters"], repeats=1))[0],
                         "dag_100_0.1_0.1_1_0.2_0.1_0.2_16.ini")

    def test_gaussian_elimination_and_fft_paper_topologies(self):
        import random

        levels, edges, _ = make_topology("gaussian_elimination", 5, random.Random(1))
        self.assertEqual(sum(map(len, levels)), 14)
        self.assertEqual(set(edges), {
            (1, 2), (1, 3), (1, 4), (1, 5),
            (2, 6), (3, 7), (4, 8), (5, 9),
            (6, 7), (6, 8), (6, 9),
            (7, 10), (8, 11), (9, 12),
            (10, 11), (10, 12), (11, 13), (12, 14), (13, 14),
        })
        levels, edges, _ = make_topology("fft", 4, random.Random(1))
        self.assertEqual([len(level) for level in levels], [1, 2, 4, 4, 4])
        self.assertEqual(set(edges), {
            (1, 2), (1, 3), (2, 4), (2, 5), (3, 6), (3, 7),
            (4, 8), (5, 8), (4, 9), (5, 9),
            (6, 10), (7, 10), (6, 11), (7, 11),
            (8, 12), (10, 12), (9, 13), (11, 13),
            (8, 14), (10, 14), (9, 15), (11, 15),
        })
        with self.assertRaisesRegex(ValueError, "power of two"):
            task_count("fft", 3)

    def test_application_graphs_ccr_profiles_and_reproducibility(self):
        for mode, size, count in (("gaussian_elimination", 5, 14), ("fft", 4, 15),
                                  ("montage", 4, 20), ("cybershake", 4, 12),
                                  ("ligo", 4, 20)):
            with self.subTest(mode=mode):
                args = dict(mode=mode, size=size, processors=4, beta=1, ccr=0.5, seed=42)
                graph = generate_application(**args)
                self.assertEqual(graph, generate_application(**args))
                self.assertEqual(len(graph.costs), count)
                self.assertEqual(sum(map(len, graph.levels)), count)
                level_of = {node: level for level, nodes in enumerate(graph.levels) for node in nodes}
                self.assertTrue(all(level_of[src] < level_of[dst] for src, dst, _ in graph.edges))
                self.assertEqual(len({(src, dst) for src, dst, _ in graph.edges}), len(graph.edges))
                self.assertLessEqual(abs(sum(cost for _, _, cost in graph.edges)
                                         - Fraction(1, 2) * graph.computation_sum), Fraction(1, 2))
                if mode == "fft":
                    for level in graph.levels:
                        self.assertEqual(len({graph.costs[node - 1] for node in level}), 1)
                    self.assertLessEqual(max(cost for _, _, cost in graph.edges) -
                                         min(cost for _, _, cost in graph.edges), 1)

        montage = generate_application(mode="montage", size=2, processors=1, beta=0, ccr=1, seed=1)
        self.assertEqual(montage.costs[3], (1360,))
        ligo = generate_application(mode="ligo", size=2, processors=1, beta=0, ccr=1, seed=1)
        self.assertEqual(ligo.costs[6:8], ((511,), (511,)))

    def test_application_batch_cli_and_invalid_size(self):
        config = {
            "mode": "fft",
            "parameters": {"size": [4, 8], "processors": [2], "beta": [1],
                           "ccr": [0.5], "average_cost": [50]},
            "graphs_per_combination": 2,
            "seed": 42,
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            result = self.run_batch(directory, config, output)
            self.assertEqual(result.returncode, 0, result.stderr)
            files = sorted(output.iterdir())
            self.assertEqual(len(files), 4)
            self.assertEqual(files[0].name, "dag_15_fft_4_0.5_1_2_1.ini")
            for path in files:
                header, body = self.read_batch_graph(path)
                self.assertEqual(header["mode"], "fft")
                graph = generate_application(mode=header["mode"], **header["parameters"],
                                             seed=header["graph_seed"])
                expected = io.StringIO()
                write_task_comm(graph, expected)
                self.assertEqual(body, expected.getvalue())
                self.assertEqual(header["ccr_actual"], float(graph.actual_ccr))
                self.assertEqual(len(header["workflows_sha256"]), 64)
            config["parameters"]["size"] = [3]
            invalid_output = Path(directory) / "invalid"
            result = self.run_batch(directory, config, invalid_output)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("power of two", result.stderr)
            self.assertFalse(invalid_output.exists())

    def test_computation_costs_are_positive(self):
        for seed in range(50):
            graph = generate(tasks=10, processors=4, beta=2, ccr=1, seed=seed, average_cost=1)
            self.assertTrue(all(cost >= 1 for row in graph.costs for cost in row))
        graph = generate(tasks=2, processors=1, fat=0.5, beta=0, ccr=1, seed=5, average_cost=1)
        self.assertTrue(all(cost >= 1 for row in graph.costs for cost in row))
        for mode, size in (("gaussian_elimination", 3), ("fft", 4), ("montage", 3), ("cybershake", 2), ("ligo", 2)):
            graph = generate_application(mode=mode, size=size, processors=4, beta=2, ccr=1, seed=1)
            self.assertTrue(all(cost >= 1 for row in graph.costs for cost in row), mode)

    def test_invalid_or_undefined_ccr_inputs(self):
        for changes in ({"tasks": 1}, {"processors": 0}, {"fat": 0},
                        {"density": -1}, {"regular": 2}, {"jump": 0}, {"beta": 2.1},
                        {"ccr": -1}, {"ccr": float("nan")}, {"average_cost": 0}):
            with self.subTest(changes=changes):
                params = self.parameters()
                params.update(changes)
                with self.assertRaises(ValueError):
                    generate(**params)
        params = self.parameters()


if __name__ == "__main__":
    unittest.main()
