"""Set matching, sensing cost, and the action distribution objective."""

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F


def assignments(raw, target, valid):
    world, logits = raw["predicted_world"], raw["object_logits"]
    if (
        world.ndim != 3
        or world.shape[-1] != 3
        or logits.shape != world.shape[:2]
        or target.ndim != 3
        or target.shape[0] != len(world)
        or target.shape[-1] != 3
        or valid.shape != target.shape[:2]
        or valid.dtype != torch.bool
        or (valid.sum(1) > world.shape[1]).any()
        or not torch.isfinite(world).all()
        or not torch.isfinite(logits).all()
        or not torch.isfinite(target[valid]).all()
    ):
        raise ValueError("Finite predicted set and separate variable-count training truth")
    b, q = logits.shape
    n = target.shape[1]
    # Replace padding NaNs and exclude their columns during assignment.
    safe = target.masked_fill(~valid[..., None], 0.0)
    with torch.no_grad():
        cost = torch.cdist(world, safe, p=1) / 60.0 - logits.sigmoid()[..., None]
        costs = cost.detach().cpu().double().numpy()
        validity = valid.detach().cpu().numpy()
    labels = np.zeros((b, q), np.float32)
    matched = np.full((b, q), n, np.int64)
    for row in range(b):
        columns = np.flatnonzero(validity[row])
        if len(columns):
            ii, jj = linear_sum_assignment(costs[row][:, columns])
            labels[row, ii] = 1.0
            matched[row, ii] = columns[jj]
    return (
        torch.as_tensor(labels, device=logits.device, dtype=logits.dtype),
        torch.as_tensor(matched, device=world.device),
        safe,
    )


def set_loss(raw, target, valid):
    """Combine target existence and position losses after matching."""
    world, logits = raw["predicted_world"], raw["object_logits"]
    labels, matched, safe = assignments(raw, target, valid)
    # Unmatched queries have zero weight in the localization loss.
    padded = torch.cat((safe, safe.new_zeros((len(safe), 1, 3))), 1)
    aligned = padded.gather(1, matched[..., None].expand(-1, -1, 3))
    counts = valid.sum(1).to(logits.dtype).clamp_min(1.0)
    position = ((world - aligned).abs().sum(-1) * labels).sum(1) / (60.0 * counts)
    existence = (
        F.binary_cross_entropy_with_logits(logits, labels, reduction="none").sum(1) / counts
    )
    return dict(
        loss=(existence + position).mean(),
        existence_BCE=existence.mean(),
        position_L1_over60m=position.mean(),
    )


@torch.no_grad()
def components(raw, target, valid):
    """Use a 60 m cutoff and a cost of 1800 square metres per false alarm or miss."""
    world, logits = raw["predicted_world"], raw["object_logits"]
    if (
        world.ndim != 3
        or world.shape[-1] != 3
        or logits.shape != world.shape[:2]
        or target.ndim != 3
        or target.shape[0] != len(world)
        or target.shape[-1] != 3
        or valid.shape != target.shape[:2]
        or valid.dtype != torch.bool
        or not world.isfinite().all()
        or not logits.isfinite().all()
        or not target[valid].isfinite().all()
        or target.device != world.device
    ):
        raise ValueError("Predicted sets and separate original regional targets")
    safe = target.masked_fill(~valid[..., None], 0.0).double()
    distance = (world.double()[:, :, None] - safe[:, None]).square().sum(-1).cpu().numpy()
    present = (logits >= 0).cpu().numpy()
    validity = valid.cpu().numpy()
    result = np.empty((len(world), 4), np.float64)
    for i in range(len(world)):
        d = distance[i][present[i]][:, validity[i]].T
        n, m = d.shape
        cost = np.zeros((n + m, n + m), np.float64)
        cost[:n, :m] = np.where(d < 3600.0, d, 3601.0)
        cost[:n, m:] = 1800.0
        cost[n:, :m] = 1800.0
        rr, cc = linear_sum_assignment(cost)
        matched = (rr < n) & (cc < m)
        tp = int(matched.sum())
        loc = float(d[rr[matched], cc[matched]].sum())
        result[i] = loc, n - tp, m - tp, loc + 1800.0 * (n + m - 2 * tp)
    return result


def action_loss(relative_cost, panel_targets, eligible):
    """Minimize KL divergence from measured to predicted action distributions."""
    n = len(relative_cost)
    assert (
        relative_cost.shape == (n, 12)
        and panel_targets.shape == (n, 13, 3)
        and eligible.shape == (n, 12)
    )
    legal = torch.cat(
        (torch.ones(n, 1, device=eligible.device, dtype=torch.bool), eligible), 1
    )
    # Each entry contains squared error divided by 1800, misses and false alarms.
    cost = panel_targets.sum(-1).detach()
    target_logp = (-cost).masked_fill(~legal, -torch.inf).log_softmax(-1)
    target = target_logp.exp()
    student = torch.cat((relative_cost.new_zeros(n, 1), -relative_cost), 1)
    student_logp = student.masked_fill(~legal, -torch.inf).log_softmax(-1)
    logdiff = torch.where(legal, target_logp - student_logp, torch.zeros_like(student))
    return (target * logdiff).sum(1).mean()
