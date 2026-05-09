from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def normalize_adjacency(A: torch.Tensor, symmetry: bool = False, add_self_loop: bool = True) -> torch.Tensor:
    """Non-negative adjacency normalization used by the DGCNN baseline."""
    A = F.relu(A)
    if symmetry:
        A = A + A.t()
    if add_self_loop:
        A = A + torch.eye(A.shape[0], device=A.device, dtype=A.dtype)
    d = torch.sum(A, dim=1)
    d_inv_sqrt = torch.rsqrt(d + 1e-10)
    D = torch.diag(d_inv_sqrt)
    return D @ A @ D


def generate_adj_powers(A: torch.Tensor, K: int) -> list[torch.Tensor]:
    """Generate [I, A, A^2, ...]. This follows the public repository implementation."""
    support = []
    I = torch.eye(A.shape[0], device=A.device, dtype=A.dtype)
    for k in range(K):
        if k == 0:
            support.append(I)
        elif k == 1:
            support.append(A)
        else:
            support.append(support[-1] @ A)
    return support


class GraphConvolution(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        nn.init.xavier_normal_(self.weight)
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x: (batch, nodes, in_features), adj: (nodes, nodes)
        out = torch.matmul(adj, x)
        out = torch.matmul(out, self.weight)
        if self.bias is not None:
            out = out + self.bias
        return out


class ChebyNetLayer(nn.Module):
    def __init__(self, in_features: int, out_features: int, K: int):
        super().__init__()
        self.K = K
        self.convs = nn.ModuleList([GraphConvolution(in_features, out_features) for _ in range(K)])

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        supports = generate_adj_powers(adj_norm, self.K)
        out = 0.0
        for conv, support in zip(self.convs, supports):
            out = out + conv(x, support)
        return F.relu(out)


class DGCNN(nn.Module):
    """Competition-adapted DGCNN.

    Expected input: (batch, channels=30, bands=5)
    Output: logits for 2 classes.
    """

    def __init__(
        self,
        num_nodes: int = 30,
        num_features: int = 5,
        k_adj: int = 3,
        graph_out: int = 64,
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
        self.bn = nn.BatchNorm1d(num_features)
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
        # BatchNorm over feature/band dimension.
        x = self.bn(x.transpose(1, 2)).transpose(1, 2)
        adj = normalize_adjacency(self.A, symmetry=self.symmetry, add_self_loop=self.add_self_loop)
        h = self.gconv(x, adj)
        h = h.reshape(h.shape[0], -1)
        h = self.dropout(F.relu(self.fc1(h)))
        h = self.dropout(F.relu(self.fc2(h)))
        return self.fc3(h)
