from abc import ABC, abstractmethod

import torch
import torch.nn.functional as F

from .scheduler import advance_timing_state, candidate_times

def out_degree(succ_mask):
    """Count the real successors of each task, excluding padding."""
    return succ_mask.sum(dim=-1)


def _select_max(logits):
    idx = logits.argmax(dim=-1)
    selected = F.one_hot(idx, logits.shape[-1]).to(logits.dtype)
    return selected, idx


def _upward_rank(w, order, succ_idx, succ_mask, succ_comm):
    batch, tasks, _ = w.shape
    indices = torch.arange(batch, device=w.device)
    average = w.mean(dim=-1)
    rank = torch.zeros_like(average)
    if succ_idx.shape[-1] == 0:
        return average
    for step in range(tasks):
        task = order[:, step]
        successors = succ_idx[indices, task]
        mask = succ_mask[indices, task]
        costs = rank.gather(1, successors) + average[indices, task].unsqueeze(1)
        costs = costs + succ_comm[indices, task]
        best = costs.masked_fill(~mask, 0).max(dim=1).values
        rank[indices, task] = torch.where(mask.any(dim=1), best, average[indices, task])
    return rank


class ListSchedulingAlgorithm(ABC):
    """Batched list-scheduling algorithm: prepares data and selects ready tasks and processors."""

    @abstractmethod
    def prepare(self, group):
        """Prepare the data the algorithm needs for one batch; the result is used for that batch only."""

    def select_task(self, prepared, ready, state, scale):
        """Return the one-hot task selection and its indices, of shape [B, N] and [B]."""
        raise NotImplementedError("The algorithm must implement task selection or override joint selection")

    def select_processor(self, prepared, task, est, eft, state, scale):
        """Return the one-hot processor selection, its indices and candidate scores, of shape [B, M], [B] and [B, M]."""
        raise NotImplementedError("The algorithm must implement processor selection or override joint selection")

    def select_assignment(self, prepared, ready, state, scale):
        """For joint selection, return the one-hot task and processor selections, their indices and processor scores.

        Returns None by default, which selects the task and the processor separately.
        """
        return None

    def detailed_fields(self, prepared, index, task_ids, order):
        """Return the algorithm-specific JSON fields for one DAG; order holds task indices in scheduling order."""
        if "rank" in prepared:
            return {"rank": prepared["rank"][index].tolist()}
        return {}


class RankedListAlgorithm(ListSchedulingAlgorithm):
    detail_matrix_names = ()

    def detailed_fields(self, prepared, index, task_ids, order):
        fields = {name: prepared[name][index].tolist() for name in self.detail_matrix_names}
        fields.update(super().detailed_fields(prepared, index, task_ids, order))
        return fields

    def select_task(self, prepared, ready, state, scale):
        logits = (prepared["rank"] / scale.unsqueeze(1)).masked_fill(~ready, float("-inf"))
        return _select_max(logits)


def _oct(group):
    w, order = group["w_batch"], group["order_batch"]
    succ_idx, succ_mask = group["succ_idx_batch"], group["succ_mask_batch"]
    succ_comm = group["succ_comm_batch"]
    batch, tasks, processors = w.shape
    result = torch.zeros_like(w)
    if succ_idx.shape[-1] == 0:
        return result
    indices = torch.arange(batch, device=w.device)
    same_processor = torch.eye(processors, dtype=torch.bool, device=w.device).view(1, 1, processors, processors)
    for step in range(tasks):
        task = order[:, step]
        successors = succ_idx[indices, task]
        mask = succ_mask[indices, task]
        comm = succ_comm[indices, task].unsqueeze(-1).unsqueeze(-1).expand(-1, -1, processors, processors)
        comm = comm.masked_fill(same_processor, 0)
        candidate = result[indices.unsqueeze(-1), successors].unsqueeze(2)
        candidate = candidate + w[indices.unsqueeze(-1), successors].unsqueeze(2)
        candidate = candidate + comm
        best = candidate.min(dim=-1).values.masked_fill(~mask.unsqueeze(-1), float("-inf"))
        row = best.max(dim=1).values
        result[indices, task] = torch.where(mask.any(dim=1).unsqueeze(-1), row, 0)
    return result


def _pcm(group):
    w, order = group["w_batch"], group["order_batch"]
    succ_idx, succ_mask = group["succ_idx_batch"], group["succ_mask_batch"]
    succ_comm = group["succ_comm_batch"]
    batch, tasks, processors = w.shape
    result = torch.zeros_like(w)
    if succ_idx.shape[-1] == 0:
        return w.clone()
    indices = torch.arange(batch, device=w.device)
    same_processor = torch.eye(processors, dtype=torch.bool, device=w.device).view(1, 1, processors, processors)
    for step in range(tasks):
        task = order[:, step]
        successors = succ_idx[indices, task]
        mask = succ_mask[indices, task]
        current = w[indices, task]
        comm = succ_comm[indices, task].unsqueeze(-1).unsqueeze(-1).expand(-1, -1, processors, processors)
        comm = comm.masked_fill(same_processor, 0)
        candidate = result[indices.unsqueeze(-1), successors].unsqueeze(2)
        candidate = candidate + w[indices.unsqueeze(-1), successors].unsqueeze(2)
        candidate = candidate + current.view(batch, 1, 1, processors)
        candidate = candidate + comm
        best = candidate.min(dim=-1).values.masked_fill(~mask.unsqueeze(-1), float("-inf"))
        row = best.max(dim=1).values
        result[indices, task] = torch.where(mask.any(dim=1).unsqueeze(-1), row, current)
    return result


class PredictiveListAlgorithm(RankedListAlgorithm):
    """Order tasks by the rank in prepared, and compute the processor-selection cost from EFT and a given prediction matrix.
    """

    processor_matrix_name = None

    def select_processor(self, prepared, task, est, eft, state, scale):
        prediction = torch.einsum("bn,bnm->bm", task, prepared[self.processor_matrix_name])
        cost = eft + prediction
        selected, idx = _select_max(-cost / scale.unsqueeze(1))
        return selected, idx, cost


class PEFTAlgorithm(PredictiveListAlgorithm):
    """PEFT: orders tasks and selects processors using the OCT."""

    processor_matrix_name = "oct"
    detail_matrix_names = ("oct",)

    def prepare(self, group):
        oct_matrix = _oct(group)
        return {"oct": oct_matrix, "rank": oct_matrix.mean(dim=-1)}


class PPTSAlgorithm(PredictiveListAlgorithm):
    """PPTS: orders tasks and selects processors using the PCM."""

    processor_matrix_name = "pcm"
    detail_matrix_names = ("pcm",)

    def prepare(self, group):
        pcm = _pcm(group)
        return {"pcm": pcm, "rank": pcm.mean(dim=-1)}


class IPPTSAlgorithm(RankedListAlgorithm):
    """Out-degree-weighted PCM priority, with EFT + LHET processor selection."""

    detail_matrix_names = ("pcm",)

    def prepare(self, group):
        pcm = _pcm(group)
        return {
            "pcm": pcm,
            "rank": pcm.mean(dim=-1) * out_degree(group["succ_mask_batch"]),
        }

    def select_processor(self, prepared, task, est, eft, state, scale):
        pcm = torch.einsum("bn,bnm->bm", task, prepared["pcm"])
        cost = eft + pcm - state["duration"]
        selected, idx = _select_max(-cost / scale.unsqueeze(1))
        return selected, idx, cost


class HEFTAlgorithm(RankedListAlgorithm):
    """HEFT: upward rank with minimum-EFT processor selection."""

    def prepare(self, group):
        return {"rank": _upward_rank(
            group["w_batch"], group["order_batch"], group["succ_idx_batch"],
            group["succ_mask_batch"], group["succ_comm_batch"],
        )}

    def select_processor(self, prepared, task, est, eft, state, scale):
        selected, idx = _select_max(-eft / scale.unsqueeze(1))
        return selected, idx, eft


class LookaheadAlgorithm(HEFTAlgorithm):
    """One-level Lookahead: tentatively schedules direct successors and minimizes their maximum EFT."""

    def select_processor(self, prepared, task, est, eft, state, scale):
        batch, processors = eft.shape
        indices = torch.arange(batch, device=eft.device)
        children = state["adj"][indices, state["task_idx"]]
        has_children = children.any(dim=1)
        max_children = int(children.sum(dim=1).max().item())
        if max_children == 0:
            return super().select_processor(prepared, task, est, eft, state, scale)
        costs = []
        for candidate in range(processors):
            candidate_idx = torch.full((batch,), candidate, dtype=torch.long, device=eft.device)
            processor = F.one_hot(candidate_idx, processors).to(eft.dtype)
            trial = advance_timing_state(state, task, processor, candidate_idx, est, eft)
            remaining = children
            maximum = torch.zeros(batch, dtype=eft.dtype, device=eft.device)
            for _ in range(max_children):
                active = remaining.any(dim=1)
                pending = (state["adj"] & remaining.unsqueeze(2)).any(dim=1)
                ready_children = remaining & ~pending
                child, child_idx = _select_max(
                    (prepared["rank"] / scale.unsqueeze(1)).masked_fill(
                        ~ready_children, float("-inf")
                    )
                )
                _, child_est, child_eft = candidate_times(
                    trial, child_idx.unsqueeze(1), scheduled_only=True
                )
                child_est, child_eft = child_est[:, 0], child_eft[:, 0]
                chosen, chosen_idx = _select_max(-child_eft / scale.unsqueeze(1))
                finish = (chosen * child_eft).sum(dim=-1)
                maximum = torch.where(active, torch.maximum(maximum, finish), maximum)
                trial = advance_timing_state(
                    trial, child, chosen, chosen_idx, child_est, child_eft, active
                )
                remaining = remaining & ~(child.bool() & active.unsqueeze(1))
            costs.append(torch.where(has_children, maximum, eft[:, candidate]))
        cost = torch.stack(costs, dim=1)
        selected, idx = _select_max(-cost / scale.unsqueeze(1))
        return selected, idx, cost


class CPOPAlgorithm(RankedListAlgorithm):
    """CPOP: bidirectional rank, the path rule from the paper, and the critical-path processor."""

    def detailed_fields(self, prepared, index, task_ids, order):
        path_members = prepared["critical_path"][index].tolist()
        fields = {
            "rank_u": prepared["rank_u"][index].tolist(),
            "rank_d": prepared["rank_d"][index].tolist(),
            "critical_path": [task_ids[j] for j in order if path_members[j]],
            "critical_processor": prepared["critical_processor"][index].item(),
        }
        fields.update(super().detailed_fields(prepared, index, task_ids, order))
        return fields

    def prepare(self, group):
        w = group["w_batch"].to(torch.float64)
        order = group["order_batch"]
        succ_idx = group["succ_idx_batch"]
        succ_mask = group["succ_mask_batch"]
        succ_comm = group["succ_comm_batch"].to(w.dtype)
        adj = group["adj_batch"]
        comm = group["comm_batch"].to(w.dtype)
        batch, tasks, _ = w.shape
        indices = torch.arange(batch, device=w.device)
        average = w.mean(dim=-1)
        upward = _upward_rank(w, order, succ_idx, succ_mask, succ_comm)
        downward = torch.zeros_like(average)

        if not (group["entry_mask_batch"].sum(dim=1) == 1).all():
            raise ValueError("CPOP requires a single-entry DAG")
        for step in range(tasks):
            task = order[:, tasks - 1 - step]
            pred_mask = adj[indices, :, task]
            costs = downward + average + comm[indices, :, task]
            downward[indices, task] = costs.masked_fill(~pred_mask, 0).max(dim=1).values

        rank = upward + downward
        entry = group["entry_mask_batch"].to(torch.long).argmax(dim=1)
        path_length = rank[indices, entry]
        tolerance = torch.finfo(rank.dtype).eps * (4 * tasks + 4) * path_length.abs()
        critical = (rank - path_length.unsqueeze(1)).abs() <= tolerance.unsqueeze(1)
        rank = torch.where(critical, path_length.unsqueeze(1), rank)
        path = torch.zeros_like(adj[:, 0, :])
        current = entry
        active = torch.ones(batch, dtype=torch.bool, device=w.device)
        failed = torch.zeros_like(active)
        for _ in range(tasks):
            path[indices, current] |= active
            if succ_idx.shape[-1] == 0:
                active = torch.zeros_like(active)
                break
            successors = succ_idx[indices, current]
            mask = succ_mask[indices, current]
            candidates = mask & critical.gather(1, successors)
            has_successor = mask.any(dim=1)
            has_candidate = candidates.any(dim=1)
            failed |= active & has_successor & ~has_candidate
            active = active & has_successor & has_candidate
            position = candidates.to(torch.long).argmax(dim=1)
            current = successors.gather(1, position.unsqueeze(1)).squeeze(1)
        if (failed | active).any():
            raise ValueError("CPOP cannot build an entry-to-exit path following the paper's rule")

        processor = (w * path.unsqueeze(-1)).sum(dim=1).argmin(dim=1)
        return {
            "rank": rank, "rank_u": upward, "rank_d": downward,
            "critical_path": path, "critical_processor": processor,
        }

    def select_task(self, prepared, ready, state, scale):
        selected, idx = super().select_task(prepared, ready, state, scale)
        return selected.to(state["w"].dtype), idx

    def select_processor(self, prepared, task, est, eft, state, scale):
        selected, idx = _select_max(-eft / scale.unsqueeze(1))
        on_path = prepared["critical_path"].gather(1, state["task_idx"].unsqueeze(1)).squeeze(1)
        fixed = prepared["critical_processor"]
        idx = torch.where(on_path, fixed, idx)
        selected = torch.where(
            on_path.unsqueeze(1), F.one_hot(fixed, eft.shape[-1]).to(eft.dtype), selected,
        )
        return selected, idx, eft
