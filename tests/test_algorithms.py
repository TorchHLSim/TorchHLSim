import tempfile
import unittest
from pathlib import Path
import subprocess
import sys
import json
from unittest.mock import patch

import torch

from torchhlsim.algorithms import HEFTAlgorithm, IPPTSAlgorithm, ListSchedulingAlgorithm, PPTSAlgorithm, out_degree
from torchhlsim.data_utils import group_dags_by_shape, load_dag_samples, parse_task_comm_text
from torchhlsim.scheduler import candidate_times, simulate_prepared
from torchhlsim.simulate import run_simulation


PAPER_DAG = """\
task 1 22 21 36
task 2 22 18 18
task 3 32 27 43
task 4 7 10 4
task 5 29 27 35
task 6 26 17 24
task 7 14 25 30
task 8 29 23 36
task 9 15 21 8
task 10 13 16 33
comm 1 2 17
comm 1 3 31
comm 1 4 29
comm 1 5 13
comm 1 6 7
comm 2 8 3
comm 2 9 30
comm 3 7 16
comm 4 8 11
comm 4 9 7
comm 5 9 57
comm 6 8 5
comm 7 10 9
comm 8 10 42
comm 9 10 7
"""

IPPTS_PAPER_DAG = """\
task 1 64 26 18
task 2 2 4 16
task 3 7 17 9
task 4 27 29 43
task 5 84 68 17
task 6 10 52 87
task 7 48 37 8
task 8 26 77 75
task 9 21 20 5
task 10 10 4 11
comm 1 2 43
comm 1 3 89
comm 1 4 34
comm 2 5 85
comm 3 6 67
comm 4 7 58
comm 5 8 46
comm 6 9 63
comm 7 9 59
comm 8 10 77
comm 9 10 19
"""

IPPTS_PAPER_PCM = [
    [299, 299, 256], [242, 274, 222], [89, 156, 156],
    [149, 149, 91], [156, 202, 189], [72, 100, 119],
    [99, 85, 40], [46, 85, 97], [41, 28, 27], [10, 4, 11],
]


class SchedulingAlgorithmTests(unittest.TestCase):
    def test_ippts_pcm_matches_ppts(self):
        texts = [
            "task 1 2.5 4\ntask 2 6 8.25\ntask 3 5 1\ncomm 1 2 3\ncomm 1 3 7.5\n",
            "task 1 5 3\ntask 2 4 8\ntask 3 7 1\ncomm 1 2 2\ncomm 2 3 0\n",
        ]
        samples = [{"name": str(i), "data": parse_task_comm_text(text)[0]}
                   for i, text in enumerate(texts)]
        for device in ([torch.device("cpu"), torch.device("cuda")] if torch.cuda.is_available()
                       else [torch.device("cpu")]):
            for group in group_dags_by_shape(samples, device=device).values():
                ippts = IPPTSAlgorithm().prepare(group)
                ppts = PPTSAlgorithm().prepare(group)
                torch.testing.assert_close(ippts["pcm"], ppts["pcm"], rtol=0, atol=0)

    def test_ippts_paper_example(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dag.ini"
            path.write_text(IPPTS_PAPER_DAG, encoding="utf-8")
            samples, skipped = load_dag_samples(path.parent)
            self.assertEqual(skipped, [])
            for device in ([torch.device("cpu"), torch.device("cuda")] if torch.cuda.is_available()
                           else [torch.device("cpu")]):
                result = run_simulation(
                    samples, path.parent, device, 1,
                    detailed=True, policy="insertion", algorithm="ippts",
                )
                dag = result["results"][0]
                self.assertEqual(result["algorithm"], "ippts")
                self.assertEqual(dag["makespan"], 192)
                self.assertEqual(dag["pcm"], IPPTS_PAPER_PCM)
                torch.testing.assert_close(
                    torch.tensor(dag["rank"]),
                    torch.tensor([854, 246, 401 / 3, 389 / 3, 547 / 3,
                                  97, 224 / 3, 76, 32, 0]),
                )
                self.assertEqual(dag["order"], [1, 2, 5, 3, 4, 6, 8, 7, 9, 10])
                self.assertEqual(
                    [dag["tasks"][i - 1]["processor"] + 1 for i in dag["order"]],
                    [3, 3, 3, 1, 3, 1, 1, 3, 1, 1],
                )
                self.assertEqual(dag["trace"][0]["processor_cost"], [299, 299, 256])

    def test_ippts_batch_out_degree_and_processor_cost(self):
        texts = [
            "task 1 2 4\ntask 2 6 8\ntask 3 5 1\ncomm 1 2 3\ncomm 1 3 7\ncomm 2 3 2\n",
            "task 1 5 3\ntask 2 4 8\ntask 3 7 1\ncomm 1 2 2\ncomm 2 3 0\n",
        ]
        samples = [{"name": str(i), "data": parse_task_comm_text(text)[0]}
                   for i, text in enumerate(texts)]
        group = next(iter(group_dags_by_shape(samples).values()))
        expected = torch.tensor([[2, 1, 0], [1, 1, 0]])
        for device in ([torch.device("cpu"), torch.device("cuda")] if torch.cuda.is_available()
                       else [torch.device("cpu")]):
            part = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in group.items()}
            torch.testing.assert_close(out_degree(part["succ_mask_batch"]).cpu(), expected)
            algorithm = IPPTSAlgorithm()
            prepared = algorithm.prepare(part)
            torch.testing.assert_close(
                prepared["rank"], prepared["pcm"].mean(dim=-1) * expected.to(device),
            )
            for i, text in enumerate(texts):
                single = [{"name": str(i), "data": parse_task_comm_text(text)[0]}]
                single_group = next(iter(group_dags_by_shape(single, device=device).values()))
                single_prepared = algorithm.prepare(single_group)
                torch.testing.assert_close(prepared["pcm"][i], single_prepared["pcm"][0])
                torch.testing.assert_close(prepared["rank"][i], single_prepared["rank"][0])
                for policy in ("append-only", "insertion"):
                    batch_outcome = simulate_prepared(
                        part["w_batch"], part["adj_batch"], part["comm_batch"],
                        algorithm, prepared, policy=policy,
                    )
                    single_outcome = simulate_prepared(
                        single_group["w_batch"], single_group["adj_batch"], single_group["comm_batch"],
                        algorithm, single_prepared, policy=policy,
                    )
                    for field in ("makespan", "order", "proc", "start", "aft"):
                        torch.testing.assert_close(batch_outcome[field][i], single_outcome[field][0])

            task = torch.tensor([[1., 0., 0.], [0., 1., 0.]], device=device)
            eft = torch.tensor([[15., 20.], [7., 13.]], device=device)
            duration = torch.tensor([[2., 4.], [4., 8.]], device=device)
            _, idx, cost = algorithm.select_processor(
                prepared, task, None, eft, {"duration": duration},
                torch.ones(2, device=device),
            )
            expected_cost = eft + torch.stack((prepared["pcm"][0, 0], prepared["pcm"][1, 1])) - duration
            torch.testing.assert_close(cost, expected_cost)
            torch.testing.assert_close(idx, expected_cost.argmin(dim=-1))

            _, idx, cost = algorithm.select_processor(
                {"pcm": torch.tensor([[[5., 7.]]], device=device)},
                torch.ones(1, 1, device=device), None,
                torch.tensor([[9., 7.]], device=device),
                {"duration": torch.tensor([[2., 2.]], device=device)},
                torch.ones(1, device=device),
            )
            self.assertEqual(cost.tolist(), [[12., 12.]])
            self.assertEqual(idx.tolist(), [0])
            _, idx = algorithm.select_task(
                {"rank": torch.tensor([[2., 2., 0.]], device=device)},
                torch.tensor([[True, True, False]], device=device),
                {}, torch.ones(1, device=device),
            )
            self.assertEqual(idx.tolist(), [0])

    def test_ippts_single_task_without_edges(self):
        data, _, _ = parse_task_comm_text("task 1 4 2\n")
        group = next(iter(group_dags_by_shape([{"name": "dag", "data": data}]).values()))
        prepared = IPPTSAlgorithm().prepare(group)
        self.assertEqual(out_degree(group["succ_mask_batch"]).tolist(), [[0]])
        self.assertEqual(prepared["pcm"].tolist(), [[[4.0, 2.0]]])
        self.assertEqual(prepared["rank"].tolist(), [[0.0]])

    def test_out_degree_uses_repaired_dag_and_merged_edges(self):
        text = ("task 1 1 2\ntask 2 1 2\ntask 3 1 2\ntask 4 1 2\n"
                "comm 1 3 0\ncomm 1 3 0\ncomm 2 4 0\n")
        data, _, _ = parse_task_comm_text(text)
        group = next(iter(group_dags_by_shape([{"name": "dag", "data": data}]).values()))
        self.assertEqual(out_degree(group["succ_mask_batch"]).tolist(), [[1, 1, 1, 1, 2, 0]])

    def test_ippts_cli_and_rejects_matrix_parameters(self):
        script = Path(__file__).resolve().parent.parent / "simulate.py"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "dag.ini").write_text(IPPTS_PAPER_DAG, encoding="utf-8")
            output = root / "result.json"
            command = [sys.executable, str(script), "--dag-dir", str(root), "--algorithm", "ippts",
                       "--device", "cpu", "--policy", "insertion", "--detailed", "--output", str(output)]
            completed = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            result = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(result["algorithm"], "ippts")
            self.assertEqual(result["results"][0]["pcm"], IPPTS_PAPER_PCM)
            self.assertEqual(result["results"][0]["makespan"], 192)
            for option in ("--priority-params", "--processor-params"):
                completed = subprocess.run(command + [option, "unused.json"], capture_output=True, text=True)
                self.assertNotEqual(completed.returncode, 0)
                self.assertIn(option, completed.stderr)

    def test_heft_paper_example(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dag.ini"
            path.write_text(PAPER_DAG, encoding="utf-8")
            samples, skipped = load_dag_samples(path.parent)
            self.assertEqual(skipped, [])
            result = run_simulation(
                samples, path.parent, torch.device("cpu"), 1,
                detailed=True, policy="insertion", algorithm="heft",
            )
        dag = result["results"][0]
        self.assertEqual(dag["makespan"], 133)
        self.assertEqual(dag["order"], [1, 5, 6, 2, 4, 3, 8, 7, 9, 10])
        self.assertEqual(
            [dag["tasks"][i - 1]["processor"] + 1 for i in dag["order"]],
            [2, 2, 3, 1, 3, 2, 1, 2, 3, 1],
        )
        self.assertAlmostEqual(dag["rank"][0], 169, places=4)
        self.assertNotIn("priority_matrix", dag)
        self.assertEqual(dag["trace"][0]["processor_cost"], dag["trace"][0]["eft"])
        self.assertEqual(result["algorithm"], "heft")

    def test_heft_batched_rank_matches_independent_recursion(self):
        texts = [
            "task 1 2 4\ntask 2 6 8\ntask 3 5 1\ncomm 1 2 3\ncomm 1 3 7\ncomm 2 3 2\n",
            "task 1 5 3\ntask 2 4 8\ntask 3 7 1\ncomm 1 2 2\ncomm 1 3 1\ncomm 2 3 0\n",
        ]
        samples = [{"name": str(i), "data": parse_task_comm_text(text)[0]}
                   for i, text in enumerate(texts)]
        group = next(iter(group_dags_by_shape(samples).values()))
        expected = torch.tensor([[18.0, 12.0, 3.0], [16.0, 10.0, 4.0]])
        for device in ([torch.device("cpu"), torch.device("cuda")] if torch.cuda.is_available()
                       else [torch.device("cpu")]):
            part = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in group.items()}
            prepared = HEFTAlgorithm().prepare(part)
            torch.testing.assert_close(prepared["rank"].cpu(), expected)

    def test_extension_selects_without_prediction_matrices(self):
        class LastReady(ListSchedulingAlgorithm):
            def prepare(self, group):
                return {}

            def select_task(self, prepared, ready, state, scale):
                idx = ready.shape[1] - 1 - ready.flip(-1).int().argmax(-1)
                return torch.nn.functional.one_hot(idx, ready.shape[1]).float(), idx

            def select_processor(self, prepared, task, est, eft, state, scale):
                idx = eft.argmax(-1)
                return torch.nn.functional.one_hot(idx, eft.shape[1]).float(), idx, -eft

        w = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
        adj = torch.zeros(1, 2, 2, dtype=torch.bool)
        outcome = simulate_prepared(w, adj, torch.zeros_like(adj, dtype=torch.float),
                                    LastReady(), {}, policy="insertion")
        self.assertEqual(outcome["order"].tolist(), [[1, 0]])
        self.assertEqual(outcome["proc"].tolist(), [[1, 1]])

    def test_candidate_times_with_multiple_predecessors_and_insertion(self):
        w = torch.tensor([[[1., 1.], [1., 1.], [2., 3.], [3., 4.]]])
        adj = torch.zeros(1, 4, 4)
        comm = torch.zeros_like(adj)
        adj[0, 0, 2] = adj[0, 1, 2] = adj[0, 0, 3] = 1
        comm[0, 0, 2], comm[0, 1, 2], comm[0, 0, 3] = 9, 4, 8
        state = {
            "w": w, "comm": comm, "_adj_f": adj,
            "aft": torch.tensor([[4., 10., 0., 0.]]),
            "assign": torch.tensor([[[1., 0.], [0., 1.], [0., 0.], [0., 0.]]]),
            "avail": torch.tensor([[17., 22.]]),
            "block_start": torch.tensor([[[0., 15.], [0., 20.]]]),
            "block_end": torch.tensor([[[2., 17.], [5., 22.]]]),
            "block_valid": torch.ones(1, 2, 2, dtype=torch.bool),
        }
        data_ready, est, eft = candidate_times(state, torch.tensor([[3, 2]]))
        self.assertEqual(data_ready.tolist(), [[[4., 12.], [14., 13.]]])
        self.assertEqual(est.tolist(), [[[4., 12.], [17., 13.]]])
        self.assertEqual(eft.tolist(), [[[7., 16.], [19., 16.]]])

    def test_joint_selection_matches_independent_scheduler(self):
        class JointCost(ListSchedulingAlgorithm):
            def __init__(self):
                self.candidates = []
                self.non_min_eft_processor = False

            def prepare(self, group):
                return {}

            def select_assignment(self, prepared, ready, state, scale):
                data_ready, est, eft = candidate_times(state)
                indices = torch.tensor([[4, 1], [3, 0]], device=eft.device)
                subset = candidate_times(state, indices)
                for actual, full in zip(subset, (data_ready, est, eft)):
                    expected = full.gather(1, indices.unsqueeze(-1).expand(-1, -1, eft.shape[-1]))
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.candidates.append(tuple(value.cpu() for value in (data_ready, est, eft)))
                costs = eft + prepared["penalty"]
                best = costs.masked_fill(~ready.unsqueeze(-1), float("inf")).flatten(1).argmin(-1)
                task_idx, proc_idx = best // eft.shape[-1], best % eft.shape[-1]
                task = torch.nn.functional.one_hot(task_idx, ready.shape[1]).to(eft.dtype)
                proc = torch.nn.functional.one_hot(proc_idx, eft.shape[-1]).to(eft.dtype)
                selected_cost = costs[torch.arange(eft.shape[0], device=eft.device), task_idx]
                selected_eft = eft[torch.arange(eft.shape[0], device=eft.device), task_idx]
                self.non_min_eft_processor |= (proc_idx != selected_eft.argmin(-1)).any().item()
                return task, task_idx, proc, proc_idx, selected_cost

        weights = [
            [[1, 8], [9, 1], [1, 9], [3, 7], [2, 5]],
            [[2, 5], [6, 1], [3, 4], [4, 2], [1, 6]],
        ]
        edges = [
            [(0, 1, 10), (1, 2, 0), (0, 3, 3), (2, 4, 2), (3, 4, 4)],
            [(0, 2, 6), (1, 2, 1), (1, 3, 3), (2, 4, 2), (3, 4, 7)],
        ]
        penalties = [
            [[0, 0], [0, 0], [20, 0], [0, 0], [0, 0]],
            [[0, 0], [0, 0], [0, 0], [0, 5], [0, 0]],
        ]
        adj = torch.zeros(2, 5, 5, dtype=torch.bool)
        comm = torch.zeros(2, 5, 5)
        for b, graph in enumerate(edges):
            for source, target, cost in graph:
                adj[b, source, target] = True
                comm[b, source, target] = cost

        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for device in devices:
            for policy in ("append-only", "insertion"):
                algorithm = JointCost()
                outcome = simulate_prepared(
                    torch.tensor(weights, dtype=torch.float, device=device),
                    adj.to(device), comm.to(device), algorithm,
                    {"penalty": torch.tensor(penalties, dtype=torch.float, device=device)},
                    policy=policy, record_trace=True,
                )
                self.assertTrue(algorithm.non_min_eft_processor)
                for b in range(2):
                    assigned, finish = [-1] * 5, [0] * 5
                    blocks = [[], []]
                    expected_order = []
                    for step in range(5):
                        ready = [i for i in range(5) if assigned[i] < 0 and all(
                            assigned[j] >= 0 for j, k, _ in edges[b] if k == i
                        )]
                        choices = []
                        for task in ready:
                            for proc in range(2):
                                arrival = max(
                                    (finish[j] + (0 if assigned[j] == proc else cost)
                                     for j, k, cost in edges[b] if k == task), default=0,
                                )
                                start = arrival
                                if policy == "append-only":
                                    start = max(start, max((end for _, end in blocks[proc]), default=0))
                                else:
                                    for begin, end in sorted(blocks[proc]):
                                        if start + weights[b][task][proc] <= begin:
                                            break
                                        start = max(start, end)
                                end = start + weights[b][task][proc]
                                self.assertEqual(algorithm.candidates[step][0][b, task, proc].item(), arrival)
                                self.assertEqual(algorithm.candidates[step][1][b, task, proc].item(), start)
                                self.assertEqual(algorithm.candidates[step][2][b, task, proc].item(), end)
                                choices.append((end + penalties[b][task][proc], task, proc, start, end))
                        _, task, proc, start, end = min(choices)
                        expected_order.append(task)
                        assigned[task], finish[task] = proc, end
                        blocks[proc].append((start, end))
                        trace = outcome["trace"][step]
                        self.assertEqual(trace["eft"][b].cpu().tolist(),
                                         algorithm.candidates[step][2][b, task].tolist())
                        self.assertEqual(
                            trace["processor_cost"][b].cpu().tolist(),
                            [algorithm.candidates[step][2][b, task, p].item() + penalties[b][task][p]
                             for p in range(2)],
                        )
                        self.assertEqual(outcome["start"][b, task].item(), start)
                    self.assertEqual(outcome["order"][b].cpu().tolist(), expected_order)
                    self.assertEqual(outcome["proc"][b].cpu().tolist(), assigned)
                    self.assertEqual(outcome["aft"][b].cpu().tolist(), finish)

    def test_joint_algorithm_supports_detailed_simulation_without_rank(self):
        class MinPair(ListSchedulingAlgorithm):
            def prepare(self, group):
                return {}

            def select_assignment(self, prepared, ready, state, scale):
                _, _, eft = candidate_times(state)
                batch, tasks, processors = eft.shape
                best = eft.masked_fill(~ready.unsqueeze(-1), float("inf")).flatten(1).argmin(-1)
                task_idx, proc_idx = best // processors, best % processors
                task = torch.nn.functional.one_hot(task_idx, tasks).to(eft.dtype)
                proc = torch.nn.functional.one_hot(proc_idx, processors).to(eft.dtype)
                cost = eft[torch.arange(batch, device=eft.device), task_idx]
                return task, task_idx, proc, proc_idx, cost

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dag.ini"
            path.write_text("task 1 4 2\ntask 2 3 6\ncomm 1 2 5\n", encoding="utf-8")
            samples, _ = load_dag_samples(path.parent)
            with patch.dict("simulate.BUILTIN_ALGORITHMS", {"joint-test": MinPair}):
                result = run_simulation(
                    samples, path.parent, torch.device("cpu"), 1,
                    detailed=True, policy="insertion", algorithm="joint-test",
                )
        dag = result["results"][0]
        self.assertNotIn("rank", dag)
        self.assertEqual(dag["order"], [1, 2])
        self.assertEqual(dag["makespan"], 8)
        self.assertEqual(dag["trace"][1]["processor_cost"], [10., 8.])

    def test_custom_algorithm_supplies_detail_fields_without_changing_simulator(self):
        class CustomHEFT(HEFTAlgorithm):
            def detailed_fields(self, prepared, index, task_ids, order):
                fields = super().detailed_fields(prepared, index, task_ids, order)
                fields["first_scheduled"] = task_ids[order[0]]
                fields["entry_rank"] = prepared["rank"][index, order[0]].item()
                return fields

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "a.ini").write_text("task 4 4 2\ntask 9 3 6\ncomm 4 9 5\n", encoding="utf-8")
            (root / "b.ini").write_text("task 7 8 3\ntask 12 2 4\ncomm 7 12 1\n", encoding="utf-8")
            samples, _ = load_dag_samples(root)
            with patch.dict("simulate.BUILTIN_ALGORITHMS", {"custom-test": CustomHEFT}):
                detailed = run_simulation(
                    samples, root, torch.device("cpu"), 2, detailed=True, algorithm="custom-test"
                )
                with patch.object(CustomHEFT, "detailed_fields", side_effect=AssertionError):
                    summary = run_simulation(
                        samples, root, torch.device("cpu"), 2, detailed=False, algorithm="custom-test"
                    )

        for item, first_id in zip(detailed["results"], (4, 7)):
            self.assertEqual(item["first_scheduled"], first_id)
            self.assertEqual(item["entry_rank"], item["rank"][0])
        self.assertNotIn("first_scheduled", summary["results"][0])

    def test_algorithm_detail_fields_cannot_overwrite_common_fields(self):
        class ConflictingHEFT(HEFTAlgorithm):
            def detailed_fields(self, prepared, index, task_ids, order):
                return {"makespan": -1, "trace": []}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "dag.ini").write_text("task 1 4 2\n", encoding="utf-8")
            samples, _ = load_dag_samples(root)
            with patch.dict("simulate.BUILTIN_ALGORITHMS", {"conflict-test": ConflictingHEFT}):
                with self.assertRaisesRegex(ValueError, "makespan.*trace"):
                    run_simulation(
                        samples, root, torch.device("cpu"), 1,
                        detailed=True, algorithm="conflict-test",
                    )

    def test_heft_cli_and_rejects_matrix_parameters(self):
        script = Path(__file__).resolve().parent.parent / "simulate.py"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "dag.ini").write_text(PAPER_DAG, encoding="utf-8")
            output = root / "result.json"
            command = [sys.executable, str(script), "--dag-dir", str(root), "--algorithm", "heft",
                       "--device", "cpu", "--policy", "insertion", "--output", str(output)]
            completed = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            result = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(result["algorithm"], "heft")
            self.assertEqual(result["results"][0]["makespan"], 133)
            completed = subprocess.run(command + ["--priority-params", "unused.json"],
                                       capture_output=True, text=True)
            self.assertNotEqual(completed.returncode, 0)
            self.assertIn("--priority-params", completed.stderr)


if __name__ == "__main__":
    unittest.main()
