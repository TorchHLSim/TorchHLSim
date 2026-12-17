import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from torchhlsim.data_utils import load_dag_samples
from torchhlsim.simulate import run_simulation


def scalar_matrices(w, edges):
    n, m = len(w), len(w[0])
    successors = [[] for _ in range(n)]
    for src, dst, cost in edges:
        successors[src].append((dst, cost))
    octs = [[0] * m for _ in range(n)]
    pcms = [[0] * m for _ in range(n)]
    for i in reversed(range(n)):
        if not successors[i]:
            pcms[i] = w[i][:]
            continue
        for k in range(m):
            octs[i][k] = max(min(octs[j][p] + w[j][p] + (0 if p == k else c)
                                 for p in range(m)) for j, c in successors[i])
            pcms[i][k] = max(min(pcms[j][p] + w[j][p] + w[i][p] + (0 if p == k else c)
                                 for p in range(m)) for j, c in successors[i])
    return octs, pcms


def scalar_schedule(w, edges, rank_matrix, processor_matrix, policy):
    n, m = len(w), len(w[0])
    pred = [[] for _ in range(n)]
    for src, dst, cost in edges:
        pred[dst].append((src, cost))
    ranks = [sum(row) / m for row in rank_matrix]
    assigned, starts, finishes = [-1] * n, [0] * n, [0] * n
    blocks, order = [[] for _ in range(m)], []
    while len(order) < n:
        ready = [i for i in range(n) if assigned[i] < 0 and
                 all(assigned[j] >= 0 for j, _ in pred[i])]
        task = min(ready, key=lambda i: (-ranks[i], i))
        est, eft = [], []
        for p in range(m):
            start = max((finishes[j] + (0 if assigned[j] == p else c)
                         for j, c in pred[task]), default=0)
            if policy == "append-only":
                start = max(start, blocks[p][-1][1] if blocks[p] else 0)
            else:
                for block_start, block_end in blocks[p]:
                    if start + w[task][p] <= block_start:
                        break
                    start = max(start, block_end)
            est.append(start)
            eft.append(start + w[task][p])
        p = min(range(m), key=lambda k: (eft[k] + processor_matrix[task][k], k))
        assigned[task], starts[task], finishes[task] = p, est[p], eft[p]
        blocks[p].append((est[p], eft[p]))
        blocks[p].sort()
        order.append(task + 1)
    return order, assigned, starts, finishes


class PredictiveAlgorithmTests(unittest.TestCase):
    def test_peft_and_ppts_paper_example(self):
        root = Path(__file__).resolve().parent.parent / "examples" / "example1" / "dags" / "peft_ppts"
        samples, skipped = load_dag_samples(root)
        self.assertEqual(skipped, [])
        self.assertEqual(len(samples), 1)
        # PPTS paper, Table 2; PEFT Fig. 2 and PPTS Table 4 report the makespans.
        pcm = [
            [143, 149, 171], [99, 96, 99], [86, 101, 102],
            [91, 88, 99], [85, 96, 91], [100, 95, 100],
            [40, 49, 49], [55, 55, 97], [41, 48, 48], [13, 16, 33],
        ]
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for device in devices:
            for algorithm, makespan in (("peft", 122), ("ppts", 115)):
                with self.subTest(device=device, algorithm=algorithm):
                    result = run_simulation(
                        samples, root, torch.device(device), 1,
                        detailed=True, policy="insertion", algorithm=algorithm,
                    )["results"][0]
                    self.assertEqual(result["makespan"], makespan)
                    if algorithm == "ppts":
                        self.assertEqual(result["pcm"], pcm)

    def test_single_task_matrices(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "single.ini").write_text("task 1 4 2\n", encoding="utf-8")
            samples, skipped = load_dag_samples(root)
            self.assertEqual(skipped, [])
            devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
            for device in devices:
                for algorithm in ("peft", "ppts"):
                    with self.subTest(device=device, algorithm=algorithm):
                        result = run_simulation(
                            samples, root, torch.device(device), 1,
                            detailed=True, algorithm=algorithm,
                        )["results"][0]
                        self.assertEqual(result["makespan"], 2)
                        if algorithm == "peft":
                            self.assertEqual(result["oct"], [[0., 0.]])
                        if algorithm == "ppts":
                            self.assertEqual(result["pcm"], [[4., 2.]])

    def test_against_independent_scalar_reference(self):
        rng = random.Random(938)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            graphs = {}
            for case in range(12):
                n, m = 6, 3
                w = [[rng.randrange(1, 100) for _ in range(m)] for _ in range(n)]
                edges = [(0, i, rng.randrange(0, 40)) for i in range(1, n)]
                edges.extend((i, n - 1, rng.randrange(0, 40)) for i in range(1, n - 1))
                edges.extend((i, j, rng.randrange(0, 40)) for i in range(1, n - 1)
                             for j in range(i + 1, n - 1) if rng.random() < 0.3)
                name = f"graph{case:02}.ini"
                lines = [f"task {i + 1} " + " ".join(map(str, row)) for i, row in enumerate(w)]
                lines.extend(f"comm {i + 1} {j + 1} {c}" for i, j, c in edges)
                (root / name).write_text("\n".join(lines), encoding="utf-8")
                graphs[name] = (w, edges)
            samples, skipped = load_dag_samples(root)
            self.assertEqual(skipped, [])
            devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
            for device in devices:
                for policy in ("append-only", "insertion"):
                    for algorithm in ("peft", "ppts"):
                        with self.subTest(device=device, policy=policy, algorithm=algorithm):
                            actual = run_simulation(
                                samples, root, torch.device(device), 4, detailed=True,
                                policy=policy, algorithm=algorithm,
                            )
                            for row in actual["results"]:
                                w, edges = graphs[row["dag"]]
                                octs, pcms = scalar_matrices(w, edges)
                                rank, processor = {
                                    "peft": (octs, octs),
                                    "ppts": (pcms, pcms),
                                }[algorithm]
                                if algorithm != "ppts":
                                    self.assertEqual(row["oct"], octs)
                                if algorithm == "ppts":
                                    self.assertEqual(row["pcm"], pcms)
                                order, assigned, starts, finishes = scalar_schedule(
                                    w, edges, rank, processor, policy,
                                )
                                self.assertEqual(row["order"], order)
                                self.assertEqual([task["processor"] for task in row["tasks"]], assigned)
                                self.assertEqual([task["start"] for task in row["tasks"]], starts)
                                self.assertEqual([task["finish"] for task in row["tasks"]], finishes)

    def test_cli_and_rejects_coefficient_files(self):
        script = Path(__file__).resolve().parent.parent / "simulate.py"
        env = dict(os.environ, PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="1")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "dag.ini").write_text("task 1 3 2\n", encoding="utf-8")
            for name in ("peft", "ppts"):
                with self.subTest(algorithm=name):
                    output = root / f"{name}.json"
                    command = [
                        sys.executable, str(script), "--dag-dir", str(root), "--algorithm", name,
                        "--device", "cpu", "--detailed", "--output", str(output),
                    ]
                    completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", env=env)
                    self.assertEqual(completed.returncode, 0, completed.stderr)
                    result = json.loads(output.read_text(encoding="utf-8"))
                    self.assertEqual(result["algorithm"], name)
                    for option in ("--priority-params", "--processor-params"):
                        completed = subprocess.run(
                            command + [option, "unused.json"], capture_output=True,
                            text=True, encoding="utf-8", env=env,
                        )
                        self.assertNotEqual(completed.returncode, 0)
                        self.assertIn(option, completed.stderr)

if __name__ == "__main__":
    unittest.main()
