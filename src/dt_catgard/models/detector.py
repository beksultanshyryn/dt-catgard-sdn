"""DT-CATGARD detector: shared encoder and two heads (sections 2.3-2.4, fig. 2.2).

Encoder, from the window W_t to one vector c_t:
  1. graph attention with edge features, 2 layers, weights shared by all T ticks
     (2.4)-(2.5)                                           -> (T, N, d)
  2. graph -> tick vector (readout). ASSUMPTION (not described in the text):
     [mean, max over node embeddings ‖ mean, max over edge embeddings ‖ freshness]
     followed by a linear layer; the edge embeddings are W_r e_uv
  3. causal dilated TCN (tick k sees ticks <= k)          -> (T, d)
  4. BiLSTM inside the past window only                   -> (T, 2h)
  5. attention over ticks (2.6): c_t = Σ β_i h_i           -> (2h)
Heads (both run on every window; the encoder is computed once):
  * classes: c_t -> 5 logits (normal + 4 attack classes), loss (2.7);
  * forecast: prediction of the traffic features x and twin state z of G_(t+τ),
    τ = 3 ticks, trained on normal windows only, loss/residual (2.8).
    ASSUMPTION: to be independent of the number of nodes, each node (edge) is
    predicted from c_t and its own embedding at the last tick of the window.

Ablation switches (table 3.3): use_twin_state (Z features, masks of Z and
freshness removed from the input), use_graph (no message passing: nodes are
embedded independently), use_attention (uniform graph weights and mean over
ticks instead of attention).
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from ..config import ModelCfg
from ..schema import (EDGE_X_IDX, EDGE_Z_IDX, N_CLASSES, N_EDGE_FEATURES, N_NODE_FEATURES, NODE_X_IDX,
                      NODE_Z_IDX)
from .layers import CausalTCN, EdgeGATLayer, TemporalAttention


def _mlp(i: int, h: int, o: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.ELU(), nn.Dropout(dropout), nn.Linear(h, o))


class DTCatGard(nn.Module):
    def __init__(self, cfg: ModelCfg):
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden_dim
        node_in = 2 * N_NODE_FEATURES   # values + masks
        edge_in = 2 * N_EDGE_FEATURES
        self.register_buffer("node_keep", self._keep_mask(N_NODE_FEATURES, NODE_Z_IDX, cfg.use_twin_state))
        self.register_buffer("edge_keep", self._keep_mask(N_EDGE_FEATURES, EDGE_Z_IDX, cfg.use_twin_state))
        if cfg.use_graph:
            layers = []
            for i in range(cfg.gat_layers):
                layers.append(EdgeGATLayer(node_in if i == 0 else d, edge_in, d, heads=cfg.num_heads,
                                           dropout=cfg.gat_dropout, use_attention=cfg.use_attention))
            self.gat = nn.ModuleList(layers)
            self.node_mlp = None
        else:
            self.gat = None
            self.node_mlp = _mlp(node_in, d, d, cfg.gat_dropout)
        self.edge_emb = nn.Linear(edge_in, d)
        self.readout = nn.Linear(4 * d + 1, cfg.tcn_channels)
        self.tcn = CausalTCN(cfg.tcn_channels, cfg.tcn_channels, cfg.tcn_kernel_size, cfg.tcn_dilations, cfg.dropout)
        self.lstm = nn.LSTM(cfg.tcn_channels, cfg.bilstm_hidden, num_layers=cfg.bilstm_layers, batch_first=True,
                            bidirectional=True, dropout=cfg.dropout if cfg.bilstm_layers > 1 else 0.0)
        hdim = 2 * cfg.bilstm_hidden
        self.tattn = TemporalAttention(hdim, cfg.attn_dim) if cfg.use_attention else None
        self.cls_head = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(hdim, N_CLASSES))
        self.fc_node = _mlp(d + hdim, cfg.forecast_hidden, N_NODE_FEATURES, cfg.dropout)
        self.fc_edge = _mlp(3 * d + hdim, cfg.forecast_hidden, N_EDGE_FEATURES, cfg.dropout)

    @staticmethod
    def _keep_mask(nf: int, z_idx, use_twin: bool) -> torch.Tensor:
        keep = torch.ones(2 * nf)
        if not use_twin:
            keep[torch.as_tensor(z_idx)] = 0.0
            keep[torch.as_tensor(z_idx) + nf] = 0.0
        return keep

    def encode(self, node: torch.Tensor, edge: torch.Tensor, fresh: torch.Tensor, edge_index: torch.Tensor,
               return_alpha: bool = False) -> Dict[str, torch.Tensor]:
        """node: (B, T, N, 32), edge: (B, T, E, 18), fresh: (B, T)."""
        b, t, n, _ = node.shape
        e_cnt = edge.shape[2]
        node = node * self.node_keep
        edge = edge * self.edge_keep
        if not self.cfg.use_twin_state:
            fresh = torch.zeros_like(fresh)
        x = node.reshape(b * t, n, -1)
        ef = edge.reshape(b * t, e_cnt, -1)
        alpha = None
        if self.gat is not None:
            for i, layer in enumerate(self.gat):
                x, a = layer(x, ef, edge_index, return_alpha=return_alpha and i == len(self.gat) - 1)
                alpha = a if a is not None else alpha
        else:
            x = torch.nn.functional.elu(self.node_mlp(x))
        eemb = torch.nn.functional.elu(self.edge_emb(ef))                 # (BT, E, d)
        tick_vec = torch.cat([x.mean(1), x.amax(1), eemb.mean(1), eemb.amax(1), fresh.reshape(b * t, 1)], dim=-1)
        z = torch.nn.functional.elu(self.readout(tick_vec)).view(b, t, -1)
        z = self.tcn(z)
        h, _ = self.lstm(z)
        if self.tattn is not None:
            c, beta = self.tattn(h)
        else:
            c, beta = h.mean(1), torch.full((b, t), 1.0 / t, device=h.device)
        out = dict(c=c, beta=beta, node_last=x.view(b, t, n, -1)[:, -1], edge_last=eemb.view(b, t, e_cnt, -1)[:, -1])
        if alpha is not None:
            out["alpha"] = alpha.view(b, t, e_cnt, -1)[:, -1]
        return out

    def forward(self, node, edge, fresh, edge_index, return_alpha: bool = False) -> Dict[str, torch.Tensor]:
        enc = self.encode(node, edge, fresh, edge_index, return_alpha=return_alpha)
        c = enc["c"]
        logits = self.cls_head(c)
        n = enc["node_last"].shape[1]
        e = enc["edge_last"].shape[1]
        cn = c.unsqueeze(1).expand(-1, n, -1)
        node_pred = self.fc_node(torch.cat([enc["node_last"], cn], -1))
        src, dst = edge_index[0], edge_index[1]
        ce = c.unsqueeze(1).expand(-1, e, -1)
        edge_pred = self.fc_edge(torch.cat([enc["node_last"][:, src], enc["node_last"][:, dst], enc["edge_last"], ce], -1))
        out = dict(logits=logits, node_pred=node_pred, edge_pred=edge_pred, beta=enc["beta"], c=c)
        if "alpha" in enc:
            out["alpha"] = enc["alpha"]
        return out

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def forecast_residual(out: Dict[str, torch.Tensor], tgt_node, tgt_node_mask, tgt_edge, tgt_edge_mask,
                      lambda_z: float, use_twin_state: bool = True, per_node: bool = False):
    """Residual (2.8): mean squared error over traffic features x + λ_z · mean absolute error
    over twin-state features z of G_(t+τ); only cells present in the target (mask = 1).

    Returns the per-window residual (B,), and optionally the per-node residual (B, N)
    used to locate the victim asset.
    """
    dev = tgt_node.device
    xn = torch.as_tensor(NODE_X_IDX, device=dev)
    zn = torch.as_tensor(NODE_Z_IDX, device=dev)
    xe = torch.as_tensor(EDGE_X_IDX, device=dev)
    ze = torch.as_tensor(EDGE_Z_IDX, device=dev)
    dn = out["node_pred"] - tgt_node
    de = out["edge_pred"] - tgt_edge
    mx = torch.cat([tgt_node_mask[..., xn].flatten(1), tgt_edge_mask[..., xe].flatten(1)], 1)
    sq = torch.cat([dn[..., xn].pow(2).flatten(1), de[..., xe].pow(2).flatten(1)], 1)
    r = (sq * mx).sum(1) / mx.sum(1).clamp_min(1.0)
    if use_twin_state:
        mz = torch.cat([tgt_node_mask[..., zn].flatten(1), tgt_edge_mask[..., ze].flatten(1)], 1)
        ab = torch.cat([dn[..., zn].abs().flatten(1), de[..., ze].abs().flatten(1)], 1)
        r = r + lambda_z * (ab * mz).sum(1) / mz.sum(1).clamp_min(1.0)
    if not per_node:
        return r
    mn = tgt_node_mask
    node_err = dn[..., xn].pow(2) * mn[..., xn]
    rn = node_err.sum(-1) / mn[..., xn].sum(-1).clamp_min(1.0)
    if use_twin_state:
        rn = rn + lambda_z * (dn[..., zn].abs() * mn[..., zn]).sum(-1) / mn[..., zn].sum(-1).clamp_min(1.0)
    return r, rn
