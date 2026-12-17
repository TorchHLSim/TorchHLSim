import torch
import torch.nn.functional as F

SCHEDULING_POLICIES = ("append-only", "insertion")


def _insertion_est(data_ready, duration, block_start, block_end, block_valid):
    """Find, for every processor in parallel, the first gap after the data-ready time that fits the task."""
    starts = torch.cat(
        (data_ready.unsqueeze(-1), torch.maximum(block_end, data_ready.unsqueeze(-1))),
        dim=-1,
    )
    gap_ends = torch.cat(
        (block_start.masked_fill(~block_valid, float("inf")),
         torch.full_like(data_ready.unsqueeze(-1), float("inf"))),
        dim=-1,
    )
    gap_valid = torch.cat(
        (torch.ones_like(data_ready.unsqueeze(-1), dtype=torch.bool), block_valid), dim=-1
    )
    feasible = gap_valid & (starts + duration.unsqueeze(-1) <= gap_ends)
    return starts.masked_fill(~feasible, float("inf")).min(dim=-1).values


def _insert_time_block(block_start, block_end, block_valid, est, eft, z, proc_idx, active=None):
    new_valid = F.one_hot(proc_idx, z.shape[-1]).bool().unsqueeze(-1)
    if active is not None:
        new_valid = new_valid & active.view(-1, 1, 1)
    insertion_pos = (block_valid & (block_end <= est.unsqueeze(-1))).sum(dim=-1)
    insertion_pos = torch.where(
        new_valid.squeeze(-1), insertion_pos,
        torch.full_like(insertion_pos, block_start.shape[-1]),
    )
    slots = torch.arange(block_start.shape[-1] + 1, device=block_start.device)
    indices = torch.where(
        slots == insertion_pos.unsqueeze(-1),
        block_start.shape[-1],
        torch.where(slots > insertion_pos.unsqueeze(-1), slots - 1, slots),
    )
    block_start = torch.cat((block_start, (z * est).unsqueeze(-1)), dim=-1)
    block_end = torch.cat((block_end, (z * eft).unsqueeze(-1)), dim=-1)
    block_valid = torch.cat((block_valid, new_valid), dim=-1)
    return (
        block_start.gather(-1, indices),
        block_end.gather(-1, indices),
        block_valid.gather(-1, indices),
    )


def _task_times(state, task=None, task_indices=None, scheduled_only=False):
    w, comm, adj_f = state["w"], state["comm"], state["_adj_f"]
    aft, assign = state["aft"], state["assign"]
    avail = state["avail"]
    if task_indices is None:
        duration = torch.einsum("bn,bnm->bm", task, w)
        c_col = torch.einsum("bn,bjn->bj", task, comm)
        a_col = torch.einsum("bn,bjn->bj", task, adj_f)
        if scheduled_only:
            a_col = a_col * state["scheduled"]
        aft = aft.unsqueeze(2)
    else:
        batch, tasks, processors = w.shape
        count = task_indices.shape[1]
        duration = w.gather(1, task_indices.unsqueeze(-1).expand(-1, -1, processors))
        columns = task_indices.unsqueeze(1).expand(-1, tasks, -1)
        c_col = comm.gather(2, columns).transpose(1, 2)
        a_col = adj_f.gather(2, columns).transpose(1, 2)
        if scheduled_only:
            a_col = a_col * state["scheduled"].unsqueeze(1)
        aft = aft.unsqueeze(1).unsqueeze(-1)
        assign = assign.unsqueeze(1)
        avail = avail.unsqueeze(1)

    arrival = aft + c_col.unsqueeze(-1) * (1.0 - assign)
    data_ready = (a_col.unsqueeze(-1) * arrival).max(dim=-2).values
    if "block_start" in state:
        block_start, block_end, block_valid = (
            state["block_start"], state["block_end"], state["block_valid"]
        )
        if task_indices is not None:
            shape = (batch, count, processors, block_start.shape[-1])
            block_start = block_start.unsqueeze(1).expand(shape)
            block_end = block_end.unsqueeze(1).expand(shape)
            block_valid = block_valid.unsqueeze(1).expand(shape)
        est = _insertion_est(data_ready, duration, block_start, block_end, block_valid)
    else:
        est = torch.maximum(avail, data_ready)
    return data_ready, est, est + duration, duration


def candidate_times(state, task_indices=None, scheduled_only=False):
    """Compute data-ready time, EST and EFT of candidate tasks on demand; all have shape [B, K, M].

    task_indices has shape [B, K]; if omitted, all tasks are evaluated. With scheduled_only=True, only
    scheduled predecessors are considered.
    """
    if task_indices is None:
        batch, tasks, _ = state["w"].shape
        task_indices = torch.arange(tasks, device=state["w"].device).expand(batch, -1)
    data_ready, est, eft, _ = _task_times(
        state, task_indices=task_indices, scheduled_only=scheduled_only
    )
    return data_ready, est, eft


def advance_timing_state(state, task, processor, proc_idx, est, eft, active=None):
    """Return a new timing state for the next step; the input is not modified and records such as
    order, start and proc are not updated.

    task and processor are one-hot tensors; proc_idx holds the processor indices.
    """
    if active is not None:
        task = task * active.unsqueeze(1)
        processor = processor * active.unsqueeze(1)
    eft_sel = (processor * eft).sum(dim=-1)
    updated = dict(state)
    updated["aft"] = state["aft"] + task * eft_sel.unsqueeze(1)
    updated["assign"] = state["assign"] + task.unsqueeze(2) * processor.unsqueeze(1)
    updated["scheduled"] = state["scheduled"] | task.bool()
    if "block_start" in state:
        updated["block_start"], updated["block_end"], updated["block_valid"] = _insert_time_block(
            state["block_start"], state["block_end"], state["block_valid"],
            est, eft, processor, proc_idx, active,
        )
    else:
        updated["avail"] = state["avail"] * (1.0 - processor) + processor * eft
    return updated


def simulate_prepared(
    w, adj, comm, algorithm, prepared,
    record_trace=False, policy="append-only",
):
    """Run the shared list-scheduling procedure through the batched algorithm interface."""
    if policy not in SCHEDULING_POLICIES:
        raise ValueError(f"Unsupported scheduling policy: {policy}")
    B, N, M = w.shape
    device = w.device
    dtype = w.dtype
    arange_b = torch.arange(B, device=device)

    scale = w.mean(dim=(1, 2)).clamp_min(1e-6)  # [B]
    adj_f = adj.to(dtype)

    aft = torch.zeros(B, N, dtype=dtype, device=device)
    assign = torch.zeros(B, N, M, dtype=dtype, device=device)  # one-hot processor of each scheduled task
    avail = torch.zeros(B, M, dtype=dtype, device=device)
    if policy == "insertion":
        block_start = torch.zeros(B, M, 0, dtype=dtype, device=device)
        block_end = torch.zeros_like(block_start)
        block_valid = torch.zeros(B, M, 0, dtype=torch.bool, device=device)
    scheduled = torch.zeros(B, N, dtype=torch.bool, device=device)

    order = torch.zeros(B, N, dtype=torch.long, device=device)
    start = torch.zeros(B, N, dtype=dtype, device=device)
    proc = torch.zeros(B, N, dtype=torch.long, device=device)
    if record_trace:
        trace = []

    for t in range(N):
        pending_pred = (adj & ~scheduled.unsqueeze(2)).any(dim=1)  # [B, N]
        ready = ~scheduled & ~pending_pred

        state = {"w": w, "adj": adj, "_adj_f": adj_f, "comm": comm, "scheduled": scheduled,
                 "aft": aft, "assign": assign, "start": start, "proc": proc,
                 "order": order, "step": t, "avail": avail}
        if policy == "insertion":
            state.update(block_start=block_start, block_end=block_end, block_valid=block_valid)
        assignment = algorithm.select_assignment(prepared, ready, state, scale)
        if assignment is None:
            y, task_idx = algorithm.select_task(prepared, ready, state, scale)
        else:
            y, task_idx, z, proc_idx, processor_cost = assignment

        data_ready, est, eft, w_sel = _task_times(state, task=y)
        state.update(task_idx=task_idx, data_ready=data_ready, duration=w_sel)
        if assignment is None:
            z, proc_idx, processor_cost = algorithm.select_processor(
                prepared, y, est, eft, state, scale
            )

        if record_trace:
            step_trace = {
                "ready": ready.detach(),
                "data_ready": data_ready.detach(),
                "est": est.detach(),
                "eft": eft.detach(),
                "processor_cost": processor_cost.detach(),
            }
            trace.append(step_trace)

        eft_sel = (z * eft).sum(dim=-1)  # [B]
        w_chosen = (z * w_sel).sum(dim=-1)

        updated = advance_timing_state(state, y, z, proc_idx, est, eft)
        aft, assign, scheduled = updated["aft"], updated["assign"], updated["scheduled"]
        if policy == "insertion":
            block_start, block_end, block_valid = (
                updated["block_start"], updated["block_end"], updated["block_valid"]
            )
        else:
            avail = updated["avail"]

        order[:, t] = task_idx
        proc[arange_b, task_idx] = proc_idx
        start[arange_b, task_idx] = (eft_sel - w_chosen).detach()

    result = {
        "makespan": aft.max(dim=1).values,
        "aft": aft,
        "proc": proc,
        "start": start,
        "order": order,
    }
    if record_trace:
        result["trace"] = trace
    return result


def critical_path_min_cost(
    w, succ_idx, succ_mask, succ_comm, entry_mask, task_order_batch, order_batch
):
    """Select the longest path     by mean execution cost and communication cost, then return the
        sum of minimum execution costs along it.

    order_batch is a topological order with the exit task first.
    """
    B, N, _ = w.shape
    arange_b = torch.arange(B, device=w.device)
    min_w = w.min(dim=-1).values
    avg_w = w.mean(dim=-1)
    path_length = torch.zeros(B, N, dtype=w.dtype, device=w.device)
    path_min_cost = torch.zeros(B, N, dtype=w.dtype, device=w.device)
    K = succ_idx.shape[-1]

    for t in range(N):
        i = order_batch[:, t]
        if K:
            successors = succ_idx[arange_b, i]
            has_successor = succ_mask[arange_b, i].any(dim=1)
            successor_lengths = path_length.gather(1, successors)
            edge_scores = (succ_comm[arange_b, i] + successor_lengths).masked_fill(
                ~succ_mask[arange_b, i], float("-inf")
            )
            best_edge_length, best_position = edge_scores.max(dim=1)
            best_successor = successors.gather(1, best_position.unsqueeze(1)).squeeze(1)
            successor_cost = path_min_cost[arange_b, best_successor]
        else:
            has_successor = torch.zeros(B, dtype=torch.bool, device=w.device)
            best_edge_length = torch.zeros(B, dtype=w.dtype, device=w.device)
            successor_cost = torch.zeros(B, dtype=w.dtype, device=w.device)

        node_path_length = avg_w[arange_b, i] + torch.where(
            has_successor, best_edge_length, torch.zeros_like(best_edge_length)
        )
        node_min_cost = min_w[arange_b, i] + torch.where(
            has_successor, successor_cost, torch.zeros_like(successor_cost)
        )
        path_length[arange_b, i] = node_path_length
        path_min_cost[arange_b, i] = node_min_cost

    ordered_entries = entry_mask.gather(1, task_order_batch)
    entry_lengths = path_length.gather(1, task_order_batch)
    longest_entry = task_order_batch.gather(
        1, entry_lengths.masked_fill(~ordered_entries, float("-inf")).argmax(dim=1, keepdim=True)
    ).squeeze(1)
    return path_min_cost[arange_b, longest_entry]


def schedule_metrics(w, adj, comm, proc, makespan, order_batch):
    """Compute speedup and the mean path slack for the selected processors, in batch."""
    batch_size, task_count, _ = w.shape
    batch_indices = torch.arange(batch_size, device=w.device)
    selected_cost = w.gather(2, proc.unsqueeze(-1)).squeeze(-1)
    cross_processor = proc.unsqueeze(2) != proc.unsqueeze(1)
    edge_cost = comm * cross_processor
    from_entry = torch.zeros_like(selected_cost)
    to_exit = torch.zeros_like(selected_cost)

    for step in range(task_count):
        task = order_batch[:, step]
        successor_mask = adj[batch_indices, task]
        successor_cost = edge_cost[batch_indices, task] + to_exit
        best = successor_cost.masked_fill(~successor_mask, 0).max(dim=1).values
        to_exit[batch_indices, task] = selected_cost[batch_indices, task] + best

    for step in range(task_count - 1, -1, -1):
        task = order_batch[:, step]
        predecessor_mask = adj[batch_indices, :, task]
        predecessor_cost = from_entry + selected_cost + edge_cost[batch_indices, :, task]
        from_entry[batch_indices, task] = predecessor_cost.masked_fill(~predecessor_mask, 0).max(dim=1).values

    speedup = w.sum(dim=1).min(dim=1).values / makespan
    slack = (makespan.unsqueeze(1) - from_entry - to_exit).mean(dim=1)
    return speedup, slack
