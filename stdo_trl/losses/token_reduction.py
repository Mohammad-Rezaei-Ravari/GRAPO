# stdo_trl/losses/token_reduction.py
import os

import torch
import torch.distributed as dist


def token_policy_loss(
    token_surrogate: torch.Tensor,
    completion_mask: torch.Tensor,
    reduction: str,
    *,
    sync_dist: bool = True,
) -> torch.Tensor:
    """Reduce [B, T] surrogate values over one distributed microbatch."""
    if token_surrogate.ndim != 2 or token_surrogate.shape != completion_mask.shape:
        raise ValueError("Expected surrogate and completion_mask of shape [B, T]")

    mask = completion_mask.bool()
    lengths = mask.sum(dim=1)
    valid = lengths > 0
    row_sums = token_surrogate.float().masked_fill(~mask, 0.0).sum(dim=1)

    if reduction == "sequence_mean":
        numerator = -(row_sums / lengths.clamp_min(1)).sum()
        count = valid.sum()
    elif reduction == "global_token_mean":
        numerator = -row_sums.sum()
        count = lengths.sum()
    else:
        raise ValueError(f"Unknown STDO_TOKEN_REDUCTION: {reduction!r}")

    if sync_dist and dist.is_available() and dist.is_initialized():
        # One collective: global count for gradients, global numerator for logging.
        stats = torch.stack((count.to(numerator.dtype), numerator.detach()))
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        denominator = stats[0].clamp_min(1)
        # Standard DDP/FSDP averages gradients across the data-parallel ranks.
        backward_loss = numerator * (dist.get_world_size() / denominator)
        global_loss = stats[1] / denominator
        return global_loss + (backward_loss - backward_loss.detach())

    return numerator / count.clamp_min(1)


def token_reduction_override(token_surrogate, completion_mask, *, sync_dist=True):
    reduction = os.environ.get("STDO_TOKEN_REDUCTION", "").strip()
    if not reduction:
        return None
    return token_policy_loss(
        token_surrogate, completion_mask, reduction, sync_dist=sync_dist
    )