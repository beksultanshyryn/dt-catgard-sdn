"""Building blocks of the DT-CATGARD encoder (section 2.3).

EdgeGATLayer -- graph attention with edge features, formulas (2.4)-(2.5):
    g_u = W_1 h_u,   ε_uv = W_e e_uv
    s_uv = LeakyReLU(a^T [g_v ‖ g_u ‖ ε_uv])
    α_uv = softmax_{u ∈ N(v)} s_uv
    h'_v = ELU(W_0 h_v + Σ_{u ∈ N(v)} α_uv g_u)
  Differences from GAT (Veličković et al., 2018): the edge vector e_uv (flow
  statistics of the channel and twin variables) enters the attention score, and
  the node's own state goes through a separate matrix W_0 instead of being one
  of the neighbours. With use_attention=False the weights are uniform
  (mean over in-neighbours) -- used by the ablation.

CausalTCN -- dilated causal 1-D convolutions with residual blocks (Bai et al.,
  2018): output at tick k depends only on ticks <= k.

TemporalAttention -- additive attention over the ticks of the window, (2.6):
    e_i = v^T tanh(W h_i + b),  β = softmax(e),  c = Σ_i β_i h_i
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def segment_softmax(scores: torch.Tensor, dst: torch.Tensor, n_nodes: int) -> torch.Tensor:
    """Softmax of edge scores grouped by target node.

    scores: (G, E, H) for G graphs that share edge_index; dst: (E,) target node of each edge.
    """
    g, e, h = scores.shape
    idx = dst.view(1, e, 1).expand(g, e, h)
    smax = torch.full((g, n_nodes, h), float("-inf"), dtype=scores.dtype, device=scores.device)
    smax = smax.scatter_reduce(1, idx, scores, reduce="amax", include_self=True)
    ex = torch.exp(scores - smax.gather(1, idx))
    denom = torch.zeros((g, n_nodes, h), dtype=scores.dtype, device=scores.device).index_add_(1, dst, ex)
    return ex / denom.gather(1, idx).clamp_min(1e-16)


class EdgeGATLayer(nn.Module):
    def __init__(self, in_dim: int, edge_dim: int, out_dim: int, heads: int = 4, dropout: float = 0.1,
                 use_attention: bool = True, negative_slope: float = 0.2):
        super().__init__()
        if out_dim % heads:
            raise ValueError("out_dim must be divisible by heads")
        self.heads, self.dh = heads, out_dim // heads
        self.w1 = nn.Linear(in_dim, out_dim, bias=False)      # W_1 (neighbours)
        self.w0 = nn.Linear(in_dim, out_dim, bias=True)       # W_0 (own state)
        self.we = nn.Linear(edge_dim, out_dim, bias=False)    # W_e (edge features)
        self.a_dst = nn.Parameter(torch.empty(heads, self.dh))
        self.a_src = nn.Parameter(torch.empty(heads, self.dh))
        self.a_edge = nn.Parameter(torch.empty(heads, self.dh))
        for p in (self.a_dst, self.a_src, self.a_edge):
            nn.init.xavier_uniform_(p)
        self.dropout = nn.Dropout(dropout)
        self.att_dropout = nn.Dropout(dropout)
        self.use_attention = use_attention
        self.negative_slope = negative_slope

    def forward(self, x: torch.Tensor, e: torch.Tensor, edge_index: torch.Tensor,
                return_alpha: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """x: (G, N, in_dim) nodes; e: (G, E, edge_dim) edges; edge_index: (2, E) shared by the G graphs."""
        g, n, _ = x.shape
        src, dst = edge_index[0], edge_index[1]
        x = self.dropout(x)
        h1 = self.w1(x).view(g, n, self.heads, self.dh)
        msg = h1[:, src]                                            # (G, E, H, dh)
        if self.use_attention:
            ee = self.we(e).view(g, -1, self.heads, self.dh)
            s = (h1[:, dst] * self.a_dst).sum(-1) + (msg * self.a_src).sum(-1) + (ee * self.a_edge).sum(-1)
            alpha = segment_softmax(F.leaky_relu(s, self.negative_slope), dst, n)
        else:
            deg = torch.zeros(n, device=x.device).index_add_(0, dst, torch.ones_like(dst, dtype=torch.float))
            alpha = (1.0 / deg.clamp_min(1.0))[dst].view(1, -1, 1).expand(g, -1, self.heads)
        alpha_d = self.att_dropout(alpha)
        agg = torch.zeros_like(h1).index_add_(1, dst, msg * alpha_d.unsqueeze(-1))
        out = F.elu(self.w0(x) + agg.reshape(g, n, -1))
        return out, (alpha if return_alpha else None)


class _TCNBlock(nn.Module):
    def __init__(self, ch: int, kernel: int, dilation: int, dropout: float):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.c1 = nn.utils.parametrizations.weight_norm(nn.Conv1d(ch, ch, kernel, dilation=dilation))
        self.c2 = nn.utils.parametrizations.weight_norm(nn.Conv1d(ch, ch, kernel, dilation=dilation))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, C, T)
        y = self.drop(F.relu(self.c1(F.pad(x, (self.pad, 0)))))
        y = self.drop(F.relu(self.c2(F.pad(y, (self.pad, 0)))))
        return F.relu(x + y)


class CausalTCN(nn.Module):
    def __init__(self, in_dim: int, channels: int, kernel: int, dilations: List[int], dropout: float):
        super().__init__()
        self.inp = nn.Linear(in_dim, channels)
        self.blocks = nn.ModuleList([_TCNBlock(channels, kernel, d, dropout) for d in dilations])

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, T, in) -> (B, T, C)
        y = self.inp(x).transpose(1, 2)
        for b in self.blocks:
            y = b(y)
        return y.transpose(1, 2)

    @staticmethod
    def receptive_field(kernel: int, dilations: List[int]) -> int:
        return 1 + 2 * (kernel - 1) * sum(dilations)


class TemporalAttention(nn.Module):
    def __init__(self, dim: int, attn_dim: int):
        super().__init__()
        self.w = nn.Linear(dim, attn_dim)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:  # (B, T, D)
        beta = torch.softmax(self.v(torch.tanh(self.w(h))).squeeze(-1), dim=1)
        return (beta.unsqueeze(-1) * h).sum(1), beta
