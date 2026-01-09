from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def poisson_multinomial_loss(
    y_pred: Tensor,
    y_true: Tensor,
    mask: Optional[Tensor] = None,
    eps: float = 1e-8,
    poisson_weight: float = 0.2,
    return_terms: bool = False,
    reduction: str = "mean",
):
    """
    Poisson-Multinomial loss for binned count tracks along a sequence.

    Typical use case:
    - y_true contains non-negative count-like values over positions (bins) for each track.
    - y_pred predicts the same shape.
    - The loss combines:
        (1) a Poisson NLL on the *total count* per track (across positions),
        (2) a multinomial-like negative log-likelihood on the *distribution* of counts along positions.

    This matches a common modeling idea:
    - First match "how many reads in total" (Poisson term),
    - Then match "where the reads go along the sequence" (multinomial term).

    Adapted from Baskerville (Calico):
    https://github.com/calico/baskerville/blob/main/src/baskerville/metrics.py#L114

    Parameters
    ----------
    y_pred : Tensor
        Predicted non-negative values, shape (B, T, L)
        B = batch size, T = number of tracks/tasks, L = sequence length (bins).
        IMPORTANT: This function assumes y_pred is in "count space" (not log space),
        because it uses log_input=False for Poisson NLL.
    y_true : Tensor
        True values, shape (B, T, L), typically non-negative counts.
    mask : Optional[Tensor]
        Optional mask, same shape (B, T, L).
        Values should be 0/1 (or in [0,1]) to exclude/include positions in sums/means.
    eps : float
        Small constant to avoid division by zero and log(0).
    poisson_weight : float
        Weight applied to the Poisson term (total counts).
    return_terms : bool
        If True, also returns the per-sample/per-track Poisson and multinomial terms.
    reduction : str
        "mean" => return scalar mean over batch and tracks,
        "none" => return per-sample/per-track loss (shape B x T).

    Returns
    -------
    Tensor or tuple
        If return_terms=False:
            loss (scalar if reduction="mean", else shape B x T)
        If return_terms=True:
            (loss, poisson_term, multinomial_term)
    """
    # Ensure computations are done in float32 for numerical stability
    y_pred = y_pred.to(torch.float32)
    y_true = y_true.to(torch.float32)

    # L is the number of positions (bins) along the sequence
    L = y_pred.shape[-1]

    # We sum / average across the positional axis (axis=2 corresponds to L in (B,T,L))
    axis = 2

    # -----------------------------
    # Compute total counts per (B,T)
    # -----------------------------
    if mask is not None:
        # Cast mask to the same dtype for multiplication
        mask = mask.to(y_pred.dtype)

        # Total predicted/true counts across positions, but only where mask==1
        # keepdim=True keeps shape (B, T, 1)
        total_y_pred = (y_pred * mask).sum(dim=axis, keepdim=True).clamp_min(eps)
        total_y_true = (y_true * mask).sum(dim=axis, keepdim=True).clamp_min(eps)

        # Number of valid positions per (B,T), used to normalize losses
        # clamp_min(1.0) avoids division by zero if mask is all zeros
        denom_tensor = mask.sum(dim=axis).clamp_min(1.0)
    else:
        # No mask: total counts across all positions
        total_y_pred = y_pred.sum(dim=axis, keepdim=True).clamp_min(eps)
        total_y_true = y_true.sum(dim=axis, keepdim=True).clamp_min(eps)

        # Number of positions (bins) for normalization
        denom = y_pred.size(axis)
        denom_tensor = None

    # -----------------------------
    # Poisson term: match total counts
    # -----------------------------
    # Squeeze the summed axis so Poisson NLL sees shape (B,T)
    squeeze_dim = axis if axis >= 0 else (y_pred.dim() + axis)

    # Poisson NLL on total predicted counts vs total true counts
    # log_input=False => expects predicted mean rate in count space (non-negative)
    # reduction="none" => returns shape (B,T)
    poisson = F.poisson_nll_loss(
        total_y_pred.squeeze(squeeze_dim),
        total_y_true.squeeze(squeeze_dim),
        log_input=False,
        reduction="none",
    )  # shape: B x T

    # Normalize Poisson loss by number of positions (or number of valid masked positions)
    if denom_tensor is None:
        poisson = poisson / float(denom)
    else:
        poisson = poisson / denom_tensor

    # -----------------------------
    # Multinomial-like term: match spatial distribution
    # -----------------------------
    # Protect against log(0) and division by zero
    y_true_safe = y_true + eps
    y_pred_safe = y_pred + eps

    # Convert predicted counts into per-position probabilities:
    # p_pred(pos) = y_pred(pos) / total_y_pred
    # log_p_pred = log(p_pred)
    log_p_pred = torch.log(y_pred_safe / total_y_pred)

    # Negative log-likelihood-like term:
    # sum over positions of y_true * (-log p_pred)
    multinomial = -(y_true_safe * log_p_pred)  # shape: B x T x L

    # Reduce over positions with masking if provided
    if mask is not None:
        # Sum only valid positions, then normalize by number of valid positions
        multinomial = (multinomial * mask).sum(dim=axis) / denom_tensor  # shape: B x T
    else:
        # Mean across all positions
        multinomial = multinomial.mean(dim=axis)  # shape: B x T

    # -----------------------------
    # Combine terms
    # -----------------------------
    loss = poisson_weight * poisson + multinomial  # shape: B x T

    # Final reduction
    if reduction == "mean":
        loss = loss.mean()  # scalar

    # Optionally return the individual components
    if return_terms:
        return loss, poisson, multinomial
    else:
        return loss
