"""GCN-based GNN baseline for node classification (Kipf & Welling, 2017).

Example from the repository root (requires NumPy and PyTorch):

    from models.GNN import GNN, load_graph
    import torch.nn.functional as F

    data = load_graph("Cora")  # or "PubMed"
    model = GNN(data["x"].size(1), 64, int(data["y"].max()) + 1)
    scores = model(data["x"], data["edge_index"])
    mask = data["train_mask"]
    loss = F.cross_entropy(scores[mask], data["y"][mask])

The model outputs logits. No privacy mechanism is applied by this baseline.
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def load_graph(name: str, *, normalize: bool = True) -> dict[str, torch.Tensor]:
    """Load a bundled Planetoid graph, leaving the original public split intact."""
    files = {"cora": "Cora.npz", "pubmed": "PubMed.npz"}
    if name.lower() not in files:
        raise ValueError("Expected Cora or PubMed")
    path = Path(__file__).resolve().parents[1] / "datasets" / files[name.lower()]
    keys = ("x", "edge_index", "y", "train_mask", "val_mask", "test_mask")
    with np.load(path, allow_pickle=False) as arrays:
        data = {key: torch.from_numpy(arrays[key]) for key in keys}
    if normalize:
        data["x"] = F.normalize(data["x"], p=1, dim=1)
    return data


class GNN(nn.Module):
    """Two GCN layers with symmetric normalization for undirected graphs.

    x has shape [nodes, features]. edge_index is a [2, edges] long tensor
    with both directions of every edge. Self-loops are handled internally.
    """

    def __init__(self, in_channels: int, hidden_channels: int,
                 out_channels: int, dropout: float = 0.5):
        super().__init__()
        self.input_proj = nn.Linear(in_channels, hidden_channels, bias=False)
        self.output_proj = nn.Linear(hidden_channels, out_channels, bias=False)
        self.hidden_bias = nn.Parameter(torch.zeros(hidden_channels))
        self.output_bias = nn.Parameter(torch.zeros(out_channels))
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _adjacency(x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        n = x.size(0)
        src, dst = edge_index
        keep = src != dst
        nodes = torch.arange(n, device=x.device)
        src = torch.cat((src[keep], nodes))
        dst = torch.cat((dst[keep], nodes))
        inv_sqrt = torch.bincount(dst, minlength=n).to(x.dtype).rsqrt()
        weights = inv_sqrt[dst] * inv_sqrt[src]
        return torch.sparse_coo_tensor(
            torch.stack((dst, src)), weights, (n, n)
        ).coalesce()

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        adj = self._adjacency(x, edge_index)
        hidden = torch.sparse.mm(adj, self.input_proj(x)) + self.hidden_bias
        hidden = self.dropout(F.relu(hidden))
        return torch.sparse.mm(adj, self.output_proj(hidden)) + self.output_bias


GCN = GNN
