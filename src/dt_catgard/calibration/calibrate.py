"""Calibration of the two heads on the validation part (section 2.4).

Temperature (2.9): logits are divided by one number T_c fitted with frozen
network weights by minimising the cross-entropy on the validation part
(Guo et al., 2017). T_c > 1 softens over-confidence; the argmax does not change.

Threshold (2.10): ε = 99th percentile of the forecast residuals of normal
validation windows, so that ~1 % of normal windows lie above it by
construction.
"""
from __future__ import annotations

import numpy as np
import torch


def fit_temperature(logits: np.ndarray, y: np.ndarray, max_iter: int = 200) -> float:
    lg = torch.as_tensor(logits, dtype=torch.float64)
    yt = torch.as_tensor(y, dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(lg / log_t.exp(), yt)
        loss.backward()
        return loss

    opt.step(closure)
    t = float(log_t.exp().item())
    return float(np.clip(t, 0.05, 50.0))


def anomaly_threshold(residuals: np.ndarray, percentile: float = 99.0) -> float:
    if len(residuals) == 0:
        raise ValueError("no normal validation windows to set the threshold")
    return float(np.percentile(residuals, percentile))
