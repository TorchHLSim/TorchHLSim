import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from torchhlsim.scheduler import _insertion_est
from tests.test_helpers import simulate_fixed as simulate


def scalar_insertion(w, adj, comm, priority, processor):
    n, m = len(w), len(w[0])
    ranks = [sum(row) / m for row in priority]
    blocks = [[] for _ in range(m)]
    starts, finishes, assigned = [0] * n, [0] * n, [-1] * n
    order, traces = [], []
    for _ in range(n):
        ready = [
            i for i in range(n)
            if assigned[i] < 0 and all(not adj[j][i] or assigned[j] >= 0 for j in range(n))
        ]
        task = min(ready, key=lambda i: (-ranks[i], i))
        data_ready, est, eft, oeft = [], [], [], []
        for p in range(m):
            arrival = max(
                (finishes[j] + (0 if assigned[j] == p else comm[j][task])
                 for j in range(n) if adj[j][task]),
                default=0,
            )
            start = arrival
            for block_start, block_end in blocks[p]:
                if start + w[task][p] <= block_start:
                    break
                start = max(start, block_end)
            data_ready.append(arrival)
            est.append(start)
            eft.append(start + w[task][p])
            oeft.append(eft[-1] + processor[task][p])
        selected = min(range(m), key=lambda p: (oeft[p], p))
        starts[task], finishes[task], assigned[task] = est[selected], eft[selected], selected
        blocks[selected].append((starts[task], finishes[task]))
        blocks[selected].sort()
        order.append(task)
        traces.append((ready, data_ready, est, eft, oeft))
    return order, assigned, starts, finishes, traces


class InsertionPolicyTests(unittest.TestCase):
    def test_gap_boundaries_and_zero_duration(self):
        # Two occupied intervals [3,5) and [8,10), followed by an unused slot.
        block_start = torch.tensor([[[3., 8., 0.]]]).expand(8, -1, -1)
        block_end = torch.tensor([[[5., 10., 0.]]]).expand(8, -1, -1)
        valid = torch.tensor([[[True, True, False]]]).expand(8, -1, -1)
        ready = torch.tensor([[0.], [1.], [4.], [6.], [6.], [9.], [3.], [4.]])
        duration = torch.tensor([[3.], [3.], [3.], [2.], [3.], [1.], [0.], [0.]])
        actual = _insertion_est(ready, duration, block_start, block_end, valid)
        self.assertEqual(actual[:, 0].tolist(), [0., 5., 5., 6., 10., 10., 3., 5.])

    def test_insertion_fills_gap_and_preserves_future_blocks(self):
        w = torch.tensor([[[1., 100.], [100., 1.], [1., 100.], [1., 100.]]])
        adj = torch.zeros(1, 4, 4, dtype=torch.bool)
        comm = torch.zeros(1, 4, 4)
        adj[0, 0, 1] = adj[0, 1, 2] = True
        comm[0, 0, 1] = 10
        priority = torch.tensor([[[4., 4.], [3., 3.], [2., 2.], [1., 1.]]])
        out = simulate(w, adj, comm, priority, torch.zeros_like(w), policy="insertion", record_trace=True)
        self.assertEqual(out["order"].tolist(), [[0, 1, 2, 3]])
        self.assertEqual(out["proc"].tolist(), [[0, 1, 0, 0]])
        self.assertEqual(out["start"].tolist(), [[0., 11., 12., 1.]])
        self.assertEqual(out["aft"].tolist(), [[1., 12., 13., 2.]])
        self.assertEqual(out["makespan"].tolist(), [13.])
        self.assertEqual(out["trace"][3]["est"].tolist(), [[1., 12.]])

    def test_batched_results_match_independent_scalar_scheduler(self):
        rng = random.Random(331)
        batch, n, m = 20, 7, 3
        w, adj, comm, priority, processor = [], [], [], [], []
        for _ in range(batch):
            w.append([[rng.randrange(0, 10) for _ in range(m)] for _ in range(n)])
            graph = [[False] * n for _ in range(n)]
            edges = [[0] * n for _ in range(n)]
            for i in range(n):
                for j in range(i + 1, n):
                    if rng.random() < 0.35:
                        graph[i][j] = True
                        edges[i][j] = rng.randrange(0, 8)
            adj.append(graph)
            comm.append(edges)
            priority.append([[rng.randrange(0, 15)] * m for _ in range(n)])
            processor.append([[rng.randrange(0, 6) for _ in range(m)] for _ in range(n)])

        out = simulate(
            torch.tensor(w, dtype=torch.float), torch.tensor(adj), torch.tensor(comm, dtype=torch.float),
            torch.tensor(priority, dtype=torch.float), torch.tensor(processor, dtype=torch.float),
            policy="insertion", record_trace=True,
        )
        for b in range(batch):
            order, assigned, starts, finishes, traces = scalar_insertion(
                w[b], adj[b], comm[b], priority[b], processor[b]
            )
            self.assertEqual(out["order"][b].tolist(), order)
            self.assertEqual(out["proc"][b].tolist(), assigned)
            self.assertEqual(out["start"][b].tolist(), starts)
            self.assertEqual(out["aft"][b].tolist(), finishes)
            for step, expected in zip(out["trace"], traces):
                ready, data_ready, est, eft, oeft = expected
                self.assertEqual(step["ready"][b].nonzero().flatten().tolist(), ready)
                self.assertEqual(step["data_ready"][b].tolist(), data_ready)
                self.assertEqual(step["est"][b].tolist(), est)
                self.assertEqual(step["eft"][b].tolist(), eft)
                self.assertEqual(step["processor_cost"][b].tolist(), oeft)


    def test_unknown_policy_is_rejected(self):
        w = torch.ones(1, 1, 1)
        with self.assertRaisesRegex(ValueError, "Unsupported scheduling policy"):
            simulate(w, torch.zeros(1, 1, 1, dtype=torch.bool), w, w, w, policy="invalid")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_insertion_cuda_matches_cpu(self):
        w = torch.tensor([[[1., 100.], [100., 1.], [1., 100.], [1., 100.]]])
        adj = torch.zeros(1, 4, 4, dtype=torch.bool)
        comm = torch.zeros(1, 4, 4)
        adj[0, 0, 1] = adj[0, 1, 2] = True
        comm[0, 0, 1] = 10
        priority = torch.tensor([[[4., 4.], [3., 3.], [2., 2.], [1., 1.]]])
        tensors = (w, adj, comm, priority, torch.zeros_like(w))
        cpu = simulate(*tensors, policy="insertion", record_trace=True)
        cuda = simulate(
            w.cuda(), adj.cuda(), comm.cuda(), priority.cuda(), torch.zeros_like(w).cuda(),
            policy="insertion", record_trace=True,
        )
        for key in ("order", "proc", "start", "aft", "makespan"):
            torch.testing.assert_close(cpu[key], cuda[key].cpu())
        for cpu_step, cuda_step in zip(cpu["trace"], cuda["trace"]):
            for key in cpu_step:
                torch.testing.assert_close(cpu_step[key], cuda_step[key].cpu())


if __name__ == "__main__":
    unittest.main()
