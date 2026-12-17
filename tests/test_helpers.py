import torch
import torch.nn.functional as F

from torchhlsim.algorithms import RankedListAlgorithm
from torchhlsim.scheduler import simulate_prepared


class FixedScoreAlgorithm(RankedListAlgorithm):
    """Test fixture with explicit task ranks and processor penalties."""

    def prepare(self, group):
        raise NotImplementedError

    def select_processor(self, prepared, task, est, eft, state, scale):
        cost = eft + torch.einsum("bn,bnm->bm", task, prepared["penalty"])
        idx = (-cost / scale.unsqueeze(1)).argmax(dim=-1)
        return F.one_hot(idx, cost.shape[-1]).to(cost.dtype), idx, cost


def simulate_fixed(w, adj, comm, priority, penalty, **kwargs):
    return simulate_prepared(
        w, adj, comm, FixedScoreAlgorithm(),
        {"rank": priority.mean(dim=-1), "penalty": penalty}, **kwargs,
    )
