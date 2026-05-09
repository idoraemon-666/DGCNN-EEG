from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

try:
    from src.dgcnn_competition.model import normalize_adjacency, ChebyNetLayer
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "Cannot import src.dgcnn_competition.model. Please install/copy the original DGCNN competition scripts first."
    ) from exc


class DGCNNInputSN(nn.Module):
    """DGCNN variant for precomputed input-level stratified normalization.

    Difference from the original competition DGCNN baseline:
    - removes the input BatchNorm layer, because features have already been
      normalized per subject before entering the model.
    - keeps learnable adjacency, graph convolution, and fully connected head.

    Expected input: (batch, channels=30, bands=5)
    Output: logits for 2 classes.
    """

    def __init__(
        self,
        num_nodes: int = 30,
        num_features: int = 5,
        k_adj: int = 5,
        graph_out: int = 128,
        n_classes: int = 2,
        hidden1: int = 64,
        hidden2: int = 16,
        dropout: float = 0.5,
        symmetry: bool = False,
        add_self_loop: bool = True,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.num_features = num_features
        self.symmetry = symmetry
        self.add_self_loop = add_self_loop
        self.gconv = ChebyNetLayer(num_features, graph_out, k_adj)
        self.fc1 = nn.Linear(num_nodes * graph_out, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.fc3 = nn.Linear(hidden2, n_classes)
        self.dropout = nn.Dropout(dropout)
        self.A = nn.Parameter(torch.empty(num_nodes, num_nodes))
        nn.init.xavier_normal_(self.A)
        for m in [self.fc1, self.fc2, self.fc3]:
            nn.init.xavier_normal_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        adj = normalize_adjacency(self.A, symmetry=self.symmetry, add_self_loop=self.add_self_loop)
        h = self.gconv(x, adj)
        h = h.reshape(h.shape[0], -1)
        h = self.dropout(F.relu(self.fc1(h)))
        h = self.dropout(F.relu(self.fc2(h)))
        return self.fc3(h)
