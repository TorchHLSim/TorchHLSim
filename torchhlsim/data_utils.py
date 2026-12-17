import sys
import warnings
from collections import deque
from collections.abc import Callable
from pathlib import Path

import torch
from torch_geometric.data import Data

PROGRESS_INTERVAL = 5000


def validate_samples(samples):
    ids_by_name = {}
    for sample in samples:
        name, data = sample["name"], sample["data"]
        task_ids = data.task_ids
        if not task_ids or len(task_ids) != len(set(task_ids)):
            raise ValueError(f"{name}: no tasks, or duplicate task IDs")
        if data.x.ndim != 2 or data.x.shape[1] == 0:
            raise ValueError(f"{name}: the task execution-cost matrix is empty")
        if not torch.isfinite(data.x).all() or (data.x < 0).any():
            raise ValueError(f"{name}: execution costs must be finite and non-negative")
        if not torch.isfinite(data.edge_attr).all() or (data.edge_attr < 0).any():
            raise ValueError(f"{name}: communication costs must be finite and non-negative")
        ids_by_name[name] = data.task_ids
    return ids_by_name


def _build_successors(edge_index, edge_attr, num_nodes):
    successors = [[] for _ in range(num_nodes)]
    succ_indices, pred_indices = edge_index.tolist()
    comm_costs = edge_attr[:, 0].tolist()
    for e, succ in enumerate(succ_indices):
        successors[pred_indices[e]].append((succ, comm_costs[e]))
    return successors


def compute_order_and_successors(edge_index, edge_attr, num_nodes):
    """Return a topological order with exit tasks first, and successor lists in input edge order."""
    successors = _build_successors(edge_index, edge_attr, num_nodes)
    dependents = [[] for _ in range(num_nodes)]
    remaining = [len(row) for row in successors]
    for pred, row in enumerate(successors):
        for succ, _ in row:
            dependents[succ].append(pred)
    queue = deque(i for i, count in enumerate(remaining) if count == 0)
    order = []
    while queue:
        task = queue.popleft()
        order.append(task)
        for pred in dependents[task]:
            remaining[pred] -= 1
            if remaining[pred] == 0:
                queue.append(pred)
    if len(order) != num_nodes:
        raise ValueError("The input graph contains a cycle; the iterative computation cannot run.")
    return order, successors


def parse_task_comm_text(dag_text):
    """
    Parse the Task-Comm text format and build a PyG Data object.
    """
    lines = dag_text.strip().split('\n')
    tasks = []
    task_ids_in_file_order = []
    edges = {}
    duplicate_edges = 0
    
    for line in lines:
        parts = line.split()
        if not parts or parts[0].startswith('//'):
            continue
        if parts[0] == 'task':
            # Format: task [id] [w_1] [w_2] ... [w_M]
            task_id = int(parts[1])
            weights = [float(x) for x in parts[2:]]
            tasks.append((task_id, weights))
            task_ids_in_file_order.append(task_id)
        elif parts[0] == 'comm':
            # Format: comm [src] [dest] [cost]
            src = int(parts[1])
            dest = int(parts[2])
            cost = float(parts[3])
            edge = (src, dest)
            if edge in edges:
                if edges[edge] != cost:
                    raise ValueError(f"Inconsistent communication costs for edge {src} -> {dest}: {edges[edge]} and {cost}")
                duplicate_edges += 1
            else:
                edges[edge] = cost

    if len(task_ids_in_file_order) != len(set(task_ids_in_file_order)):
        raise ValueError("Duplicate task IDs")
    if tasks:
        task_ids = set(task_ids_in_file_order)
        if any(src not in task_ids or dst not in task_ids for src, dst in edges):
            raise ValueError("A communication edge refers to a nonexistent task")
        has_predecessor = {dst for _, dst in edges}
        has_successor = {src for src, _ in edges}
        entries = [task_id for task_id in task_ids_in_file_order if task_id not in has_predecessor]
        exits = [task_id for task_id in task_ids_in_file_order if task_id not in has_successor]

        def add_virtual_task():
            candidate = len(tasks) + 1
            if candidate in task_ids:
                candidate = max(task_ids) + 1
            task_ids.add(candidate)
            task_ids_in_file_order.append(candidate)
            tasks.append((candidate, [0.0] * len(tasks[0][1])))
            return candidate

        if len(entries) > 1:
            entry = add_virtual_task()
            edges.update({(entry, task_id): 0.0 for task_id in entries})
        if len(exits) > 1:
            exit_task = add_virtual_task()
            edges.update({(task_id, exit_task): 0.0 for task_id in exits})
            
    # Sort tasks by ID
    tasks.sort(key=lambda x: x[0])
    
    N = len(tasks)
    M = len(tasks[0][1]) if N > 0 else 0
    
    # Extract the execution-cost matrix W [N, M]
    W_matrix = [t[1] for t in tasks]
    
    # Map task IDs to indices 0..N-1
    id_map = {t[0]: idx for idx, t in enumerate(tasks)}
    task_order = [id_map[task_id] for task_id in task_ids_in_file_order]
    
    # Build the edge structure. Edges are reversed (successor -> predecessor) to match the bottom-up recursion used by PEFT.
    succ_indices = []
    prec_indices = []
    edge_attributes = []
    
    for (src, dest), cost in edges.items():
        u = id_map[src]
        v = id_map[dest]
        # Reverse the edge so that information flows from exit tasks back to entry tasks
        succ_indices.append(v)
        prec_indices.append(u)
        edge_attributes.append([cost])
        
    # Build the standard PyG Data object
    data = Data()
    data.x = torch.tensor(W_matrix, dtype=torch.float) # shape: [N, M]
    data.task_order = torch.tensor(task_order, dtype=torch.long)
    data.task_ids = [task_id for task_id, _ in tasks]
    data.edge_index = torch.tensor([succ_indices, prec_indices], dtype=torch.long) # shape: [2, E]
    data.edge_attr = torch.tensor(edge_attributes, dtype=torch.float).reshape(-1, 1) # shape: [E, 1]
    data.duplicate_edges = duplicate_edges
    
    return data, N, M


def parse_task_comm_file(path: Path) -> Data:
    data, _, _ = parse_task_comm_text(path.read_text(encoding="utf-8"))
    return data


def _pad_successors(successors, K):
    """Pad variable-length successor lists to a fixed length K and return (succ_idx, succ_mask, succ_comm), each of shape [N, K]."""
    num_nodes = len(successors)
    indices, masks, costs = [], [], []
    for succ_list in successors:
        padding = K - len(succ_list)
        indices.append([succ_task for succ_task, _ in succ_list] + [0] * padding)
        masks.append([True] * len(succ_list) + [False] * padding)
        costs.append([comm_cost for _, comm_cost in succ_list] + [0.0] * padding)

    return (
        torch.tensor(indices, dtype=torch.long).reshape(num_nodes, K),
        torch.tensor(masks, dtype=torch.bool).reshape(num_nodes, K),
        torch.tensor(costs, dtype=torch.float).reshape(num_nodes, K),
    )


def load_dag_samples(
    dag_dir="dags",
    limit=None,
    seed=0,
    progress_interval=None,
    file_pattern="*.ini",
    dag_parser: Callable[[Path], Data] | None = None,
):
    """Load DAGs; a custom parser receives a file path and returns a PyG Data object."""
    import random

    if progress_interval is not None and progress_interval <= 0:
        raise ValueError("progress interval must be greater than 0")
    paths = sorted(Path(dag_dir).glob(file_pattern))
    if limit is not None and limit < len(paths):
        paths = random.Random(seed).sample(paths, limit)

    samples, skipped = [], []
    parser = dag_parser or parse_task_comm_file
    for completed, path in enumerate(paths, 1):
        try:
            data = parser(path)
            if not isinstance(data, Data):
                raise TypeError("The DAG parser must return torch_geometric.data.Data")
            samples.append({"name": path.name, "data": data})
        except Exception as exc:
            skipped.append((path.name, f"failed to parse: {exc}"))
        if progress_interval is not None and (
            completed % progress_interval == 0 or completed == len(paths)
        ):
            print(f"Loading progress: {completed}/{len(paths)} DAGs", file=sys.stderr, flush=True)
    duplicate_count = sum(sample["data"].duplicate_edges for sample in samples)
    if duplicate_count:
        affected_count = sum(sample["data"].duplicate_edges > 0 for sample in samples)
        warnings.warn(
            f"Merged {duplicate_count} duplicate edges with identical communication costs in {affected_count} DAGs",
            stacklevel=2,
        )
    return samples, skipped


def group_dags_by_shape(samples, device=None, progress_interval=None, progress_label="Data preparation"):
    """Group DAGs by (N, M) and build the tensors needed for scheduling simulation.

    Besides the fields required by the recursive computation (w_batch / order_batch / succ_*), this
    provides a dense adj_batch [B, N, N] (bool; True if there is an edge j -> i) and comm_batch
    [B, N, N] (edge communication costs). The optional progress counts only the per-DAG topological
    sort and base tensor construction, not the later construction and transfer of the grouped tensors.
    """
    if progress_interval is not None and progress_interval <= 0:
        raise ValueError("progress interval must be greater than 0")
    raw_groups = {}
    for sample in samples:
        N, M = sample["data"].x.shape
        raw_groups.setdefault((N, int(M)), []).append(sample)

    grouped = {}
    completed = 0
    for (N, M), group_samples in raw_groups.items():
        orders, task_orders, successors_list, adj_list, comm_list, entry_masks = [], [], [], [], [], []
        max_k = 0
        for sample in group_samples:
            data = sample["data"]
            task_orders.append(data.task_order)
            try:
                order, successors = compute_order_and_successors(
                    data.edge_index, data.edge_attr, N
                )
            except ValueError as exc:
                raise ValueError(f"{sample['name']}: {exc}") from exc
            orders.append(order)
            successors_list.append(successors)
            max_k = max(max_k, max((len(s) for s in successors), default=0))

            # edge_index[0] is the destination task and edge_index[1] the source task (see parse_task_comm_text).
            src, dst = data.edge_index[1], data.edge_index[0]
            adj = torch.zeros(N, N, dtype=torch.bool)
            comm = torch.zeros(N, N, dtype=torch.float)
            adj[src, dst] = True
            comm[src, dst] = data.edge_attr[:, 0]
            adj_list.append(adj)
            comm_list.append(comm)
            entry_mask = torch.ones(N, dtype=torch.bool)
            entry_mask[dst] = False
            entry_masks.append(entry_mask)
            completed += 1
            if progress_interval is not None and (
                completed % progress_interval == 0 or completed == len(samples)
            ):
                print(
                    f"{progress_label} progress (topological sort and base tensors): {completed}/{len(samples)} DAGs",
                    file=sys.stderr,
                    flush=True,
                )

        padded = [_pad_successors(s, max_k) for s in successors_list]
        grouped[(N, M)] = {
            "names": [s["name"] for s in group_samples],
            "w_batch": torch.stack([s["data"].x for s in group_samples]).to(device),
            "order_batch": torch.tensor(orders, dtype=torch.long, device=device),
            "task_order_batch": torch.stack(task_orders).to(device),
            "succ_idx_batch": torch.stack([p[0] for p in padded]).to(device),
            "succ_mask_batch": torch.stack([p[1] for p in padded]).to(device),
            "succ_comm_batch": torch.stack([p[2] for p in padded]).to(device),
            "adj_batch": torch.stack(adj_list).to(device),
            "comm_batch": torch.stack(comm_list).to(device),
            "entry_mask_batch": torch.stack(entry_masks).to(device),
        }

    return grouped


def slice_group(group, idx):
    """Select a subset of samples from a group (idx is a LongTensor)."""
    out = {}
    for key, value in group.items():
        if key == "names":
            out[key] = [value[i] for i in idx.tolist()]
        else:
            out[key] = value[idx.to(value.device)]
    return out
