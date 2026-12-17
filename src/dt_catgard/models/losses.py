"""Loss functions (2.7) and (2.8).

(2.7) classification: class-weighted cross-entropy + λ_f · focal term (Lin et al.,
2017) + λ_g · L2 regularisation of the weights. The class weights w_k counter
the imbalance (60 % normal, 4 × 10 % attacks).
(2.8) forecast: squared error over traffic features x + λ_z · L1 error over twin
state z of G_(t+τ); trained on normal windows only (see detector.forecast_residual).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def classification_loss(logits: torch.Tensor, y: torch.Tensor, class_w: torch.Tensor,
                        gamma: float = 2.0, lambda_f: float = 0.5) -> torch.Tensor:
    logp = F.log_softmax(logits, dim=-1)
    logp_y = logp.gather(1, y[:, None]).squeeze(1)
    w = class_w[y]
    ce = -w * logp_y
    focal = -w * (1.0 - logp_y.exp()).pow(gamma) * logp_y
    return (ce + lambda_f * focal).sum() / w.sum().clamp_min(1e-8)


def l2_penalty(model: nn.Module) -> torch.Tensor:
    """λ_g term of (2.7): squared L2 norm of the weights (parameters with more than one dimension).

    A layer with weight normalisation (the TCN convolutions, w = g·v/‖v‖) contributes its actual
    weight w: ‖w‖² = Σ g², and v is not penalised. The loss does not depend on ‖v‖, so a penalty on
    v has nothing to balance it in a channel that gets no gradient from the data (a ReLU channel that
    is never active): Adam turns the tiny penalty gradient into steps of the size of the learning
    rate and ‖v‖ of that channel shrinks towards 0. The forward pass does not notice (v/‖v‖ is a unit
    vector), but the CUDA backward of weight_norm computes 1/‖v‖³ in float32, which overflows below
    ‖v‖ ≈ 1.4e-13 and gives inf·0 = NaN -- the non-finite gradients of the stand training
    (13.10.2026, from about the 8th epoch on).
    """
    terms, done = [], set()
    for m in model.modules():
        plists = getattr(m, "parametrizations", None)
        if not isinstance(plists, nn.ModuleDict):
            continue
        for tname, plist in plists.items():
            if type(plist[0]).__name__ == "_WeightNorm":
                terms.append(plist.original0.pow(2).sum())          # ‖w‖² = Σ g² (rows of v/‖v‖ are unit)
            else:
                w = getattr(m, tname)
                if w.dim() > 1:
                    terms.append(w.pow(2).sum())
            done.update(id(p) for p in plist.parameters())
    terms += [p.pow(2).sum() for p in model.parameters() if p.requires_grad and p.dim() > 1 and id(p) not in done]
    return torch.stack(terms).sum() if terms else torch.zeros(())


def forecast_loss(residual: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Mean residual (2.8) over windows with weight 1 (clean normal windows)."""
    return (residual * weight).sum() / weight.sum().clamp_min(1.0)
