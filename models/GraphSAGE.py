"""Mean-aggregation GraphSAGE baseline (Hamilton, Ying & Leskovec, 2017).

Example from the repository root (requires PyTorch and NumPy):

    from models.GNN import load_graph
    from models.GraphSAGE import GraphSAGE

    data = load_graph("PubMed")  # or "Cora"
    model = GraphSAGE(data["x"].size(1), 64, int(data["y"].max()) + 1)
    logits = model(data["x"], data["edge_index"])

This is a full-batch node classifier, with optional per-layer neighbor
sampling in training mode. It does not itself provide differential privacy.
"""

import torch
from torch import nn
from torch.nn import functional as F


class GraphSAGE(nn.Module):
    """Mean neighbor aggregation with a separate self contribution.

    edge_index is a [2, edges] long tensor of source and destination IDs.
    Set fanouts=(None, None) to use all neighbors during training.
    Evaluation always uses all neighbors. Isolated nodes use self features.
    """

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int,
                 dropout: float = 0.5, fanouts=(5, 5)):
        super().__init__()
        if len(fanouts) != 2 or any(
            k is not None and (type(k) is not int or k < 1) for k in fanouts
        ):
            raise ValueError("Supply two positive integers or None per layer")
        self.fanouts = tuple(fanouts)
        self.first = nn.Linear(2 * in_channels, hidden_channels)
        self.second = nn.Linear(2 * hidden_channels, out_channels)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _mean(x, edge_index, fanout):
        src, dst = edge_index
        keep = src != dst
        src, dst = src[keep], dst[keep]
        n = x.size(0)
        degree = torch.bincount(dst, minlength=n)
        if fanout is not None:
            # Random order within each destination, without replacement.
            order = torch.randperm(dst.numel(), device=x.device)
            order = order[dst[order].argsort(stable=True)]
            offsets = degree.cumsum(0) - degree
            rank = torch.arange(dst.numel(), device=x.device) - offsets[dst[order]]
            chosen = order[rank < fanout]
            src, dst = src[chosen], dst[chosen]
            degree = degree.clamp_max(fanout)
        weights = degree.clamp_min(1).to(x.dtype).reciprocal()[dst]
        adj = torch.sparse_coo_tensor(torch.stack((dst, src)), weights, (n, n))
        return torch.sparse.mm(adj, x)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        k1, k2 = self.fanouts if self.training else (None, None)
        mean = self._mean(x, edge_index, k1)
        hidden = self.first(torch.cat((x, mean), dim=1))
        hidden = self.dropout(F.relu(hidden))
        mean = self._mean(hidden, edge_index, k2)
        return self.second(torch.cat((hidden, mean), dim=1))
