"""Baseline models of table 3.1: Random Forest, 1D-CNN, LSTM, CNN-LSTM, Attention-LSTM.

Input: "flow-only" data (position 1, section 4.5) -- the Flow and Distribution
groups of table 2.2 (11 of 25 items): per tick the 4 distribution features of
every node and the 7 flow features of every edge, flattened, over the same
window of 20 ticks. No twin state, no graph structure.
ASSUMPTION: the dissertation does not list the inputs, architectures or
hyper-parameters of the baselines; the ones below are conventional choices of
similar size. Random Forest gets window statistics (mean, std, min, max, last)
of the flow-only features.

Control for the reviewers (train.baseline_inputs = full, models named <model>_twin):
the same models on every input of DT-CATGARD (full_inputs), so that a difference
to DT-CATGARD is not just a difference of inputs.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn as nn

from ..schema import EDGE_FLOW_ONLY_IDX, N_CLASSES, N_EDGE_FEATURES, N_NODE_FEATURES, NODE_FLOW_ONLY_IDX
from .layers import TemporalAttention


def flow_only(node: torch.Tensor, edge: torch.Tensor) -> torch.Tensor:
    """(B, T, N, 32), (B, T, E, 18) -> (B, T, N·4 + E·7) normalised flow-only values."""
    b, t = node.shape[:2]
    nv = node[..., :N_NODE_FEATURES][..., torch.as_tensor(NODE_FLOW_ONLY_IDX, device=node.device)]
    ev = edge[..., :N_EDGE_FEATURES][..., torch.as_tensor(EDGE_FLOW_ONLY_IDX, device=edge.device)]
    return torch.cat([nv.reshape(b, t, -1), ev.reshape(b, t, -1)], dim=-1)


def full_inputs(node: torch.Tensor, edge: torch.Tensor, fresh: torch.Tensor) -> torch.Tensor:
    """(B, T, N, 32), (B, T, E, 18), (B, T) -> (B, T, N·32 + E·18 + 1): every input of DT-CATGARD -- the
    normalised traffic and twin-state values with their masks, and the freshness -- flattened per tick."""
    b, t = node.shape[:2]
    return torch.cat([node.reshape(b, t, -1), edge.reshape(b, t, -1), fresh.reshape(b, t, 1)], dim=-1)


def baseline_inputs(batch: Dict[str, torch.Tensor], inputs: str = "flow") -> torch.Tensor:
    """Input of a baseline for a batch: flow_only (table 3.1) or full_inputs (train.baseline_inputs)."""
    if inputs == "flow":
        return flow_only(batch["node"], batch["edge"])
    if inputs == "full":
        return full_inputs(batch["node"], batch["edge"], batch["fresh"])
    raise ValueError(f"unknown train.baseline_inputs {inputs!r} (flow | full)")


def window_stats(x: np.ndarray) -> np.ndarray:
    """(B, T, F) -> (B, 5F): mean, std, min, max, last tick."""
    return np.concatenate([x.mean(1), x.std(1), x.min(1), x.max(1), x[:, -1]], axis=1)


class CNN1D(nn.Module):
    def __init__(self, f: int, ch: int = 128, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(f, ch, 3, padding=1), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Conv1d(ch, ch, 3, padding=1), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(ch, N_CLASSES))

    def forward(self, x):  # (B, T, F)
        return self.head(self.net(x.transpose(1, 2)).amax(-1))


class LSTMClf(nn.Module):
    def __init__(self, f: int, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(f, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, N_CLASSES))

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.head(h[:, -1])


class CNNLSTM(nn.Module):
    def __init__(self, f: int, ch: int = 128, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(f, ch, 3, padding=1), nn.ReLU(), nn.Dropout(dropout))
        self.lstm = nn.LSTM(ch, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, N_CLASSES))

    def forward(self, x):
        y = self.conv(x.transpose(1, 2)).transpose(1, 2)
        h, _ = self.lstm(y)
        return self.head(h[:, -1])


class AttentionLSTM(nn.Module):
    def __init__(self, f: int, hidden: int = 128, attn: int = 128, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(f, hidden, batch_first=True)
        self.attn = TemporalAttention(hidden, attn)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, N_CLASSES))

    def forward(self, x):
        h, _ = self.lstm(x)
        c, _ = self.attn(h)
        return self.head(c)


DEEP_BASELINES = {"cnn1d": CNN1D, "lstm": LSTMClf, "cnn_lstm": CNNLSTM, "attention_lstm": AttentionLSTM}
BASELINE_DISPLAY = {"random_forest": "Random Forest", "cnn1d": "1D-CNN", "lstm": "LSTM", "cnn_lstm": "CNN-LSTM",
                    "attention_lstm": "Attention-LSTM", "dtcatgard": "DT-CATGARD"}
BASELINE_DISPLAY.update({m + "_twin": BASELINE_DISPLAY[m] + " + двойник"
                         for m in ("random_forest", "cnn1d", "lstm", "cnn_lstm", "attention_lstm")})
