import json
import random
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import torch

from torchhlsim.algorithms import CPOPAlgorithm
from torchhlsim.data_utils import group_dags_by_shape, load_dag_samples, parse_task_comm_text
from torchhlsim.scheduler import simulate_prepared
from torchhlsim.simulate import run_simulation


PAPER_DAG = """\
task 1 14 16 9
task 2 13 19 18
task 3 11 13 19
task 4 13 8 17
task 5 12 13 10
task 6 13 16 9
task 7 7 15 11
task 8 5 11 14
task 9 18 12 20
task 10 21 7 16
comm 1 2 18
comm 1 3 12
comm 1 4 9
comm 1 5 11
comm 1 6 14
comm 2 8 19
comm 2 9 16
comm 3 7 23
comm 4 8 27
comm 4 9 23
comm 5 9 13
comm 6 8 15
comm 7 10 17
comm 8 10 11
comm 9 10 13
"""


def scalar_reference(w, edges, policy):
    n, m = len(w), len(w[0])
    succ = [[] for _ in range(n)]
    pred = [[] for _ in range(n)]
    for src, dst, cost in edges:
        succ[src].append((dst, cost))
        pred[dst].append((src, cost))
    average = [Fraction(sum(row), m) for row in w]
    upward = [Fraction(0) for _ in range(n)]
    downward = [Fraction(0) for _ in range(n)]
    for i in reversed(range(n)):
        upward[i] = average[i] + max((cost + upward[j] for j, cost in succ[i]), default=0)
    for i in range(n):
        downward[i] = max((downward[j] + average[j] + cost for j, cost in pred[i]), default=0)
    rank = [a + b for a, b in zip(upward, downward)]
    path = [0]
    while succ[path[-1]]:
        path.append(next(j for j, _ in succ[path[-1]] if rank[j] == rank[0]))
    cp = min(range(m), key=lambda p: sum(w[i][p] for i in path))
    processors = [-1] * n
    starts = [0] * n
    finish = [0] * n
    blocks = [[] for _ in range(m)]
    order = []
    while len(order) < n:
        ready = [i for i in range(n) if processors[i] < 0 and
                 all(processors[j] >= 0 for j, _ in pred[i])]
        task = min(ready, key=lambda i: (-rank[i], i))
        est, eft = [], []
        for p in range(m):
            arrival = max((finish[j] + (0 if processors[j] == p else c)
                           for j, c in pred[task]), default=0)
            if policy == "append-only":
                start = max(arrival, blocks[p][-1][1] if blocks[p] else 0)
            else:
                start = arrival
                for block_start, block_end in blocks[p]:
                    if start + w[task][p] <= block_start:
                        break
                    start = max(start, block_end)
            est.append(start)
            eft.append(start + w[task][p])
        p = cp if task in path else min(range(m), key=lambda p: eft[p])
        processors[task], starts[task], finish[task] = p, est[p], eft[p]
        blocks[p].append((est[p], eft[p]))
        blocks[p].sort()
        order.append(task)
    return upward, downward, path, cp, order, processors, starts, finish


class CPOPTests(unittest.TestCase):
    def test_paper_example(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dag.ini"
            path.write_text(PAPER_DAG, encoding="utf-8")
            samples, skipped = load_dag_samples(path.parent)
            self.assertEqual(skipped, [])
            devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
            for device in devices:
                result = run_simulation(samples, path.parent, torch.device(device), 1,
                                        detailed=True, policy="insertion", algorithm="cpop")
                dag = result["results"][0]
                self.assertEqual(result["algorithm"], "cpop")
                self.assertEqual(dag["critical_path"], [1, 2, 9, 10])
                self.assertEqual(dag["critical_processor"], 1)
                self.assertEqual(dag["makespan"], 86)
                self.assertEqual(dag["order"], [1, 2, 3, 7, 4, 5, 9, 6, 8, 10])
                self.assertEqual([task["processor"] for task in dag["tasks"]],
                                 [1, 1, 0, 2, 1, 2, 0, 2, 1, 1])
                self.assertEqual([task["start"] for task in dag["tasks"]],
                                 [0, 16, 28, 25, 35, 42, 39, 54, 65, 79])
                self.assertEqual([task["finish"] for task in dag["tasks"]],
                                 [16, 35, 39, 42, 48, 51, 46, 68, 77, 86])
                torch.testing.assert_close(torch.tensor(dag["rank_u"]),
                                           torch.tensor([108, 77, 80, 80, 69, 190/3,
                                                         128/3, 107/3, 133/3, 44/3]))
                torch.testing.assert_close(torch.tensor(dag["rank_d"]),
                                           torch.tensor([0, 31, 25, 22, 24, 27,
                                                         187/3, 200/3, 191/3, 280/3]))

    def test_paper_path_rule_takes_first_critical_successor_not_longest_edge(self):
        text = ("task 1 1 1\ntask 2 1 1\ntask 3 1 1\ntask 4 1 1\n"
                "comm 1 2 1\ncomm 2 4 1\ncomm 2 3 1\ncomm 3 4 1\n")
        data, _, _ = parse_task_comm_text(text)
        group = next(iter(group_dags_by_shape([{"name": "shortcut", "data": data}]).values()))
        prepared = CPOPAlgorithm().prepare(group)
        self.assertEqual(prepared["critical_path"].tolist(), [[True, True, False, True]])
        self.assertEqual(prepared["critical_processor"].tolist(), [0])

    def test_float_ties_and_repaired_multi_entry_exit(self):
        text = ("task 10 0.1 0.2 0.3\ntask 20 0.1 0.2 0.3\n"
                "task 30 0.1 0.2 0.3\ntask 40 0.1 0.2 0.3\n"
                "comm 10 30 0.1\ncomm 20 40 0.1\n")
        data, _, _ = parse_task_comm_text(text)
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for device in devices:
            group = next(iter(group_dags_by_shape(
                [{"name": "repaired", "data": data}], device=torch.device(device)).values()))
            prepared = CPOPAlgorithm().prepare(group)
            self.assertEqual(prepared["critical_path"].tolist(),
                             [[True, True, True, False, True, False]])
            self.assertEqual(prepared["critical_processor"].tolist(), [0])
            self.assertEqual(prepared["rank"][0, 2], prepared["rank"][0, 3])

    def test_single_task_and_processor_constraint(self):
        data, _, _ = parse_task_comm_text("task 1 4 2\n")
        group = next(iter(group_dags_by_shape([{"name": "single", "data": data}]).values()))
        algorithm = CPOPAlgorithm()
        prepared = algorithm.prepare(group)
        self.assertEqual(prepared["critical_path"].tolist(), [[True]])
        self.assertEqual(prepared["critical_processor"].tolist(), [1])
        selected, idx, costs = algorithm.select_processor(
            prepared, torch.ones(1, 1), None, torch.tensor([[2., 10.]]),
            {"task_idx": torch.tensor([0])}, torch.ones(1),
        )
        self.assertEqual(idx.tolist(), [1])
        self.assertEqual(selected.tolist(), [[0., 1.]])
        self.assertEqual(costs.tolist(), [[2., 10.]])
        invalid = dict(group)
        invalid["entry_mask_batch"] = torch.zeros_like(group["entry_mask_batch"])
        with self.assertRaisesRegex(ValueError, "CPOP requires a single-entry DAG"):
            algorithm.prepare(invalid)

    def test_fraction_reference_random_batches(self):
        rng = random.Random(1837)
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        samples, references = [], []
        for sample in range(48):
            n, m = 7, 3
            w = [[rng.randrange(1, 15) for _ in range(m)] for _ in range(n)]
            if sample % 2:
                pairs = {(0, i) for i in range(1, n - 1)}
                pairs.update((i, n - 1) for i in range(1, n - 1))
                pairs.update((i, j) for i in range(1, n - 1)
                             for j in range(i + 1, n - 1) if rng.random() < 0.3)
            else:
                pairs = {(i, i + 1) for i in range(n - 1)}
                pairs.update((i, j) for i in range(n)
                             for j in range(i + 2, n) if rng.random() < 0.3)
            edges = [(i, j, rng.randrange(0, 9)) for i, j in sorted(pairs)]
            rng.shuffle(edges)
            text = "".join(f"task {i+1} {' '.join(map(str, row))}\n" for i, row in enumerate(w))
            text += "".join(f"comm {i+1} {j+1} {c}\n" for i, j, c in edges)
            samples.append({"name": str(sample), "data": parse_task_comm_text(text)[0]})
            references.append({policy: scalar_reference(w, edges, policy)
                               for policy in ("append-only", "insertion")})
        for device in devices:
            group = next(iter(group_dags_by_shape(samples, device=torch.device(device)).values()))
            algorithm = CPOPAlgorithm()
            prepared = algorithm.prepare(group)
            for policy in ("append-only", "insertion"):
                result = simulate_prepared(group["w_batch"], group["adj_batch"], group["comm_batch"],
                                           algorithm, prepared, policy=policy)
                for i, ref_by_policy in enumerate(references):
                    up, down, path, cp, order, proc, start, finish = ref_by_policy[policy]
                    torch.testing.assert_close(prepared["rank_u"][i].cpu(),
                                               torch.tensor([float(x) for x in up], dtype=torch.float64))
                    torch.testing.assert_close(prepared["rank_d"][i].cpu(),
                                               torch.tensor([float(x) for x in down], dtype=torch.float64))
                    self.assertEqual(prepared["critical_path"][i].nonzero().flatten().tolist(), sorted(path))
                    self.assertEqual(prepared["critical_processor"][i].item(), cp)
                    for field, expected in (("order", order), ("proc", proc),
                                            ("start", start), ("aft", finish)):
                        self.assertEqual(result[field][i].tolist(), expected, (device, policy, i, field))

    def test_cli_and_invalid_coefficients(self):
        script = Path(__file__).resolve().parent.parent / "simulate.py"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "dag.ini").write_text(PAPER_DAG, encoding="utf-8")
            output = root / "result.json"
            command = [sys.executable, str(script), "--dag-dir", str(root), "--algorithm", "cpop",
                       "--device", "cpu", "--policy", "insertion", "--detailed", "--output", str(output)]
            completed = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            data = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(data["results"][0]["critical_path"], [1, 2, 9, 10])
            self.assertEqual(data["results"][0]["makespan"], 86)
            for flag in ("--priority-params", "--processor-params"):
                rejected = subprocess.run(command + [flag, "unused.json"], capture_output=True, text=True)
                self.assertNotEqual(rejected.returncode, 0)
                self.assertIn(flag, rejected.stderr)


if __name__ == "__main__":
    unittest.main()
