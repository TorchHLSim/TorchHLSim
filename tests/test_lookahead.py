import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from torchhlsim.algorithms import LookaheadAlgorithm
from torchhlsim.data_utils import load_dag_samples
from torchhlsim.scheduler import advance_timing_state, candidate_times, simulate_prepared
from torchhlsim.simulate import run_simulation


def scalar_lookahead(w, edges, policy):
    n, m = len(w), len(w[0])
    pred, succ = [[] for _ in range(n)], [[] for _ in range(n)]
    for src, dst, cost in edges:
        pred[dst].append((src, cost))
        succ[src].append((dst, cost))
    rank = [0] * n
    for i in reversed(range(n)):
        rank[i] = sum(w[i]) / m + max(
            (cost + rank[j] for j, cost in succ[i]), default=0,
        )
    assigned, starts, finishes = [-1] * n, [0] * n, [0] * n
    blocks, order, scores = [[] for _ in range(m)], [], []

    def times(task, assignments, end_times, timelines):
        est, eft = [], []
        for p in range(m):
            start = max(
                (end_times[j] + (0 if assignments[j] == p else cost)
                 for j, cost in pred[task] if assignments[j] >= 0),
                default=0,
            )
            if policy == "append-only":
                start = max(start, max((end for _, end in timelines[p]), default=0))
            else:
                for begin, end in timelines[p]:
                    if start + w[task][p] <= begin:
                        break
                    start = max(start, end)
            est.append(start)
            eft.append(start + w[task][p])
        return est, eft

    def place(task, p, est, eft, assignments, end_times, timelines):
        assignments[task], end_times[task] = p, eft[p]
        timelines[p].append((est[p], eft[p]))
        timelines[p].sort()

    while len(order) < n:
        ready = [i for i in range(n) if assigned[i] < 0 and
                 all(assigned[j] >= 0 for j, _ in pred[i])]
        task = min(ready, key=lambda i: (-rank[i], i))
        est, eft = times(task, assigned, finishes, blocks)
        costs = []
        for p in range(m):
            if not succ[task]:
                costs.append(eft[p])
                continue
            trial_assigned, trial_finish = assigned[:], finishes[:]
            trial_blocks = [timeline[:] for timeline in blocks]
            place(task, p, est, eft, trial_assigned, trial_finish, trial_blocks)
            remaining = {j for j, _ in succ[task]}
            trial_ends = []
            while remaining:
                candidates = [i for i in remaining
                              if all(j not in remaining for j, _ in pred[i])]
                child = min(candidates, key=lambda i: (-rank[i], i))
                child_est, child_eft = times(child, trial_assigned, trial_finish, trial_blocks)
                chosen = min(range(m), key=lambda k: (child_eft[k], k))
                place(child, chosen, child_est, child_eft, trial_assigned, trial_finish, trial_blocks)
                trial_ends.append(child_eft[chosen])
                remaining.remove(child)
            costs.append(max(trial_ends))
        p = min(range(m), key=lambda k: (costs[k], k))
        starts[task] = est[p]
        place(task, p, est, eft, assigned, finishes, blocks)
        order.append(task)
        scores.append(costs)
    return order, assigned, starts, finishes, scores


class LookaheadTests(unittest.TestCase):
    def test_lookahead_paper_example(self):
        text = """\
task 1 19 41 34
task 2 28 46 20
task 3 36 34 62
task 4 15 25 37
task 5 30 50 54
task 6 33 35 59
task 7 12 20 21
task 8 13 22 24
task 9 41 68 73
comm 1 2 31
comm 1 3 89
comm 1 4 80
comm 1 5 17
comm 2 6 45
comm 2 7 59
comm 3 6 31
comm 3 8 14
comm 4 6 73
comm 5 7 41
comm 5 8 33
comm 6 9 65
comm 7 9 78
comm 8 9 7
"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "paper.ini").write_text(text, encoding="utf-8")
            samples, skipped = load_dag_samples(root)
            self.assertEqual(skipped, [])
            devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
            for device in devices:
                for policy in ("append-only", "insertion"):
                    with self.subTest(device=device, policy=policy):
                        result = run_simulation(
                            samples, root, torch.device(device), 1, detailed=True,
                            policy=policy, algorithm="lookahead",
                        )["results"][0]
                        self.assertEqual(result["makespan"], 184)
                        self.assertEqual(result["order"], [1, 4, 2, 3, 5, 6, 7, 8, 9])
                        self.assertEqual(
                            [item["processor"] for item in result["tasks"]],
                            [0, 0, 0, 0, 1, 0, 0, 1, 0],
                        )
                        step = next(step for step in result["trace"] if step["task_id"] == 7)
                        self.assertEqual(step["eft"], [143., 141., 148.])
                        self.assertEqual(step["processor_cost"], [184., 260., 267.])
                        self.assertEqual(result["trace"][-1]["processor_cost"],
                                         result["trace"][-1]["eft"])

    def test_lookahead_batched_against_independent_scalar(self):
        rng = random.Random(1903)
        n, m = 7, 3
        graphs = []
        for case in range(8):
            w = [[3 * rng.randrange(1, 12) for _ in range(m)] for _ in range(n)]
            edges = [(i, j, rng.randrange(0, 15))
                     for i in range(n) for j in range(i + 1, n)
                     if rng.random() < (0.25 if case % 2 else 0.6)]
            graphs.append((w, edges))
        weights = torch.tensor([w for w, _ in graphs], dtype=torch.float)
        adj = torch.zeros(len(graphs), n, n, dtype=torch.bool)
        comm = torch.zeros(len(graphs), n, n)
        for b, (w, edges) in enumerate(graphs):
            for src, dst, cost in edges:
                adj[b, src, dst], comm[b, src, dst] = True, cost
        succ_indices = torch.zeros(len(graphs), n, n, dtype=torch.long)
        succ_mask = torch.zeros(len(graphs), n, n, dtype=torch.bool)
        succ_comm = torch.zeros(len(graphs), n, n)
        for b, (_, edges) in enumerate(graphs):
            by_source = [[] for _ in range(n)]
            for src, dst, cost in edges:
                by_source[src].append((dst, cost))
            for src, children in enumerate(by_source):
                for k, (dst, cost) in enumerate(children):
                    succ_indices[b, src, k], succ_mask[b, src, k] = dst, True
                    succ_comm[b, src, k] = cost
        group = {
            "w_batch": weights, "order_batch": torch.arange(n - 1, -1, -1).expand(len(graphs), -1),
            "succ_idx_batch": succ_indices, "succ_mask_batch": succ_mask,
            "succ_comm_batch": succ_comm,
        }
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for device in devices:
            part = {key: value.to(device) for key, value in group.items()}
            for policy in ("append-only", "insertion"):
                with self.subTest(device=device, policy=policy):
                    algorithm = LookaheadAlgorithm()
                    result = simulate_prepared(
                        part["w_batch"], adj.to(device), comm.to(device),
                        algorithm, algorithm.prepare(part), policy=policy, record_trace=True,
                    )
                    for b, (w, edges) in enumerate(graphs):
                        order, assigned, starts, finishes, scores = scalar_lookahead(w, edges, policy)
                        self.assertEqual(result["order"][b].cpu().tolist(), order)
                        self.assertEqual(result["proc"][b].cpu().tolist(), assigned)
                        self.assertEqual(result["start"][b].cpu().tolist(), starts)
                        self.assertEqual(result["aft"][b].cpu().tolist(), finishes)
                        for trace, expected in zip(result["trace"], scores):
                            self.assertEqual(trace["processor_cost"][b].cpu().tolist(), expected)

    def test_candidate_times_can_ignore_unscheduled_predecessors(self):
        adj = torch.zeros(1, 3, 3, dtype=torch.bool)
        adj[0, 0, 2] = adj[0, 1, 2] = True
        comm = torch.zeros(1, 3, 3)
        comm[0, 0, 2], comm[0, 1, 2] = 2., 100.
        state = {
            "w": torch.ones(1, 3, 2), "adj": adj, "_adj_f": adj.float(), "comm": comm,
            "aft": torch.tensor([[4., 0., 0.]]),
            "assign": torch.tensor([[[1., 0.], [0., 0.], [0., 0.]]]),
            "scheduled": torch.tensor([[True, False, False]]), "avail": torch.tensor([[4., 0.]]),
        }
        child = torch.tensor([[2]])
        self.assertEqual(candidate_times(state, child)[0].tolist(), [[[100., 100.]]])
        self.assertEqual(candidate_times(state, child, scheduled_only=True)[0].tolist(),
                         [[[4., 6.]]])

    def test_trial_timing_state_is_isolated_and_respects_active_mask(self):
        state = {
            "aft": torch.zeros(2, 2), "assign": torch.zeros(2, 2, 2),
            "scheduled": torch.zeros(2, 2, dtype=torch.bool), "avail": torch.zeros(2, 2),
            "block_start": torch.zeros(2, 2, 0), "block_end": torch.zeros(2, 2, 0),
            "block_valid": torch.zeros(2, 2, 0, dtype=torch.bool),
        }
        task = torch.tensor([[1., 0.], [1., 0.]])
        proc = torch.tensor([[0., 1.], [0., 1.]])
        idx = torch.tensor([1, 1])
        est = torch.tensor([[0., 2.], [0., 3.]])
        eft = torch.tensor([[1., 5.], [1., 7.]])
        trial = advance_timing_state(state, task, proc, idx, est, eft, torch.tensor([True, False]))
        self.assertEqual(state["aft"].tolist(), [[0., 0.], [0., 0.]])
        self.assertEqual(state["block_start"].shape[-1], 0)
        self.assertEqual(trial["aft"].tolist(), [[5., 0.], [0., 0.]])
        self.assertEqual(trial["scheduled"].tolist(), [[True, False], [False, False]])
        self.assertEqual(trial["assign"][1].tolist(), [[0., 0.], [0., 0.]])
        self.assertEqual(trial["block_valid"][:, :, 0].tolist(), [[False, True], [False, False]])
        self.assertEqual(trial["block_start"][0, 1, 0].item(), 2.)
        self.assertEqual(trial["block_end"][0, 1, 0].item(), 5.)

    def test_lookahead_single_task_and_cli(self):
        script = Path(__file__).resolve().parent.parent / "simulate.py"
        env = dict(os.environ, PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="1")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "single.ini").write_text("task 1 4 2\n", encoding="utf-8")
            output = root / "result.json"
            command = [
                sys.executable, str(script), "--dag-dir", str(root), "--algorithm", "lookahead",
                "--device", "cpu", "--policy", "insertion", "--detailed", "--output", str(output),
            ]
            completed = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", env=env)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            result = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(result["algorithm"], "lookahead")
            self.assertEqual(result["results"][0]["makespan"], 2)
            self.assertEqual(result["results"][0]["trace"][0]["processor_cost"], [4., 2.])


if __name__ == "__main__":
    unittest.main()
