"""Hand-computed cases for the scheduling simulator. Run from the repository root: python -m tests.test_scheduler

Three tasks and two processors; edges 1->2 (c=2) and 1->3 (c=1).
w: t1=[2,3], t2=[4,1], t3=[3,2]
"""
import unittest

import torch

from tests.test_helpers import simulate_fixed as simulate


def build():
    w = torch.tensor([[[2.0, 3.0], [4.0, 1.0], [3.0, 2.0]]])
    adj = torch.zeros(1, 3, 3, dtype=torch.bool)
    comm = torch.zeros(1, 3, 3)
    adj[0, 0, 1] = adj[0, 0, 2] = True
    comm[0, 0, 1] = 2.0
    comm[0, 0, 2] = 1.0
    return w, adj, comm


class SchedulerTests(unittest.TestCase):
    def test_case1_processor_mat_zero(self):
        # Priority t1 > t2 > t3; the processor prediction matrix is all zeros, so processors are chosen by EFT alone.
        # t1: EFT=[2,3] -> p0, AFT=2
        # t2: EST=[2,4] EFT=[6,5] -> p1, AFT=5
        # t3: EST=[2,5] EFT=[5,7] -> p0, AFT=5
        w, adj, comm = build()
        rank = torch.tensor([[[9.0, 9.0], [5.0, 5.0], [4.0, 4.0]]])
        processor_mat = torch.zeros(1, 3, 2)
        out = simulate(w, adj, comm, rank, processor_mat)
        self.assertEqual(out["order"].tolist(), [[0, 1, 2]])
        self.assertEqual(out["proc"].tolist(), [[0, 1, 0]])
        self.assertEqual(out["aft"].tolist(), [[2.0, 5.0, 5.0]])
        self.assertEqual(out["makespan"].tolist(), [5.0])

    def test_case2_processor_mat_changes_processor(self):
        # Processor prediction for t1 is [5,0]: O_EFT=[7,3] -> p1, AFT=3
        # t2: EST=[5,3] EFT=[9,4] -> p1, AFT=4
        # t3: EST=[4,4] EFT=[7,6] -> p1, AFT=6
        w, adj, comm = build()
        rank = torch.tensor([[[9.0, 9.0], [5.0, 5.0], [4.0, 4.0]]])
        processor_mat = torch.zeros(1, 3, 2)
        processor_mat[0, 0] = torch.tensor([5.0, 0.0])
        out = simulate(w, adj, comm, rank, processor_mat)
        self.assertEqual(out["proc"].tolist(), [[1, 1, 1]])
        self.assertEqual(out["aft"].tolist(), [[3.0, 4.0, 6.0]])
        self.assertEqual(out["start"].tolist(), [[0.0, 3.0, 4.0]])
        self.assertEqual(out["makespan"].tolist(), [6.0])

    def test_rank_order(self):
        # t3 has a higher rank than t2, so t3 is scheduled first.
        w, adj, comm = build()
        rank = torch.tensor([[[9.0, 9.0], [4.0, 4.0], [5.0, 5.0]]])
        out = simulate(w, adj, comm, rank, torch.zeros(1, 3, 2))
        self.assertEqual(out["order"].tolist(), [[0, 2, 1]])

    def test_append_only_does_not_fill_idle_gap(self):
        w = torch.tensor([[[1.0, 100.0], [100.0, 1.0], [1.0, 100.0], [1.0, 100.0]]])
        adj = torch.zeros(1, 4, 4, dtype=torch.bool)
        comm = torch.zeros(1, 4, 4)
        adj[0, 0, 1] = adj[0, 1, 2] = True
        comm[0, 0, 1] = 10
        rank = torch.tensor([[[4.0, 4.0], [3.0, 3.0], [2.0, 2.0], [1.0, 1.0]]])
        out = simulate(w, adj, comm, rank, torch.zeros_like(w), record_trace=True)
        self.assertEqual(out["order"].tolist(), [[0, 1, 2, 3]])
        self.assertEqual(out["proc"].tolist(), [[0, 1, 0, 0]])
        self.assertEqual(out["start"].tolist(), [[0.0, 11.0, 12.0, 13.0]])
        self.assertEqual(out["makespan"].tolist(), [14.0])
        self.assertEqual(out["trace"][3]["est"].tolist(), [[13.0, 12.0]])


if __name__ == "__main__":
    unittest.main()
