"""Training helpers for the two sensing models and the cooperation agent."""

import math

import numpy as np
import torch

from .large_model import LargeModel
from .losses import action_loss, components, set_loss
from .packets import packet, subset
from .small_model import SmallModel
from .summary import edge_reports


def encode_frozen(fuser, full):
    """Cache frozen features to score alternative sets for a single request."""
    av = full["available"]
    n = len(av)
    rr, ss = av.nonzero(as_tuple=True)
    tokens = fuser.projection(full["features"][rr, ss])
    tokens = (
        tokens
        + fuser.geometry(
            fuser.pose(full["station_position"][rr, ss], full["station_yaw"][rr, ss])
        )[:, None]
    )
    encoded = fuser.station_encoder(tokens)
    memory = encoded.new_zeros(n, 12, 64, 512)
    memory[rr, ss] = encoded
    rq = full["request"]
    query = (
        fuser.queries.weight[None]
        + fuser.geometry(fuser.pose(rq["position"], rq["yaw"]))[:, None]
    )
    return memory, query


def decode_frozen(fuser, full, prepared, owner, selected):
    memory, query = prepared
    world = query.new_empty(len(owner), 16, 3)
    logits = query.new_empty(len(owner), 16)
    counts = selected.sum(1)
    for k in counts.unique(sorted=True).tolist():
        rows = (counts == k).nonzero(as_tuple=True)[0]
        site = selected[rows].nonzero(as_tuple=True)[1].reshape(len(rows), k)
        who = owner[rows]
        mem = memory[who[:, None], site].reshape(len(rows), 64 * k, 512)
        raw = fuser.output(fuser.decoder(query[who], mem))
        offset = 100.0 * raw[..., :3]
        yaw = full["request"]["yaw"][who]
        co, si = yaw.cos()[:, None], yaw.sin()[:, None]
        world[rows] = full["request"]["position"][who, None] + torch.stack(
            (
                co * offset[..., 0] - si * offset[..., 1],
                si * offset[..., 0] + co * offset[..., 1],
                offset[..., 2],
            ),
            -1,
        )
        logits[rows] = raw[..., 3]
    return dict(predicted_world=world, object_logits=logits)


def measured_batch(reg, fuser, d, take, rng, device, cached):
    """Column zero is STOP. Columns 1 through 12 are single-device changes."""
    n = len(take)
    selected = np.zeros((n, 12), bool)
    legal = np.zeros((n, 12), bool)
    panels = np.zeros((n, 13, 3), np.float32)
    outcomes = 0
    for low in range(0, n, reg["feedback_owners"]):
        high = min(low + reg["feedback_owners"], n)
        indices = take[low:high]
        full = packet(d, indices, device)
        av = full["available"].cpu().numpy()
        roles = full["request"]["station_index"].cpu().numpy()
        b = len(indices)
        eligible = av.copy()
        eligible[np.arange(b), roles] = False
        base = np.zeros(b, np.uint16)
        for i in range(b):
            helpers = np.flatnonzero(eligible[i])
            k = int(rng.integers(len(helpers) + 1))
            chosen = rng.choice(helpers, k, replace=False)
            base[i] = np.uint16((1 << int(roles[i])) + int((1 << chosen).sum()))
        selected[low:high] = ((base[:, None] >> np.arange(12)) & 1).astype(bool)
        legal[low:high] = eligible
        codes = np.repeat(base[:, None], 13, axis=1)
        codes[:, 1:] ^= (1 << np.arange(12, dtype=np.uint16))[None]
        wanted = np.column_stack((np.ones(b, bool), eligible))
        key = np.arange(b, dtype=np.int64)[:, None] * 4096 + codes
        unique, inverse = np.unique(key[wanted], return_inverse=True)
        owner = unique // 4096
        masks = ((unique[:, None] % 4096 >> np.arange(12)) & 1).astype(bool)
        at = np.searchsorted(d["observation_ids"], d["request_ids"][indices])
        assert np.array_equal(d["observation_ids"][at], d["request_ids"][indices])
        target = torch.from_numpy(d["target"][at]).to(device)
        valid = torch.from_numpy(d["valid"][at]).to(device)
        values = np.zeros((len(unique), 3), np.float32)
        with torch.inference_mode():
            encoded = encode_frozen(fuser, full) if cached else None
            order = np.argsort(masks.sum(1), kind="stable")
            for lo in range(0, len(order), reg["fusion_micro"]):
                sl = order[lo : lo + reg["fusion_micro"]]
                own = torch.from_numpy(owner[sl]).to(device)
                mask = torch.from_numpy(masks[sl]).to(device)
                if cached:
                    prediction = decode_frozen(fuser, full, encoded, own, mask)
                else:
                    prediction, _ = fuser(**subset(full, own), selected=mask)
                pp = components(prediction, target[own], valid[own])
                pp[:, 0] /= 1800.0
                values[sl] = pp[:, :3].astype(np.float32)
        panels[low:high][wanted] = values[inverse]
        outcomes += len(unique)
    assert np.isfinite(panels).all()
    return selected, legal, panels, outcomes


def gauge_gradients(model):
    # Remove numerical residuals in the shared key bias that cancels in softmax.
    for module in model.modules():
        if (
            isinstance(module, torch.nn.MultiheadAttention)
            and module.in_proj_bias.grad is not None
        ):
            d = module.embed_dim
            module.in_proj_bias.grad[d : 2 * d].zero_()


def _agent_update(model, comp, params, opt, full, selected, eligible, target, micro):
    dev = next(model.parameters()).device
    opt.zero_grad(set_to_none=True)
    total = 0.0
    n = len(selected)
    for lo in range(0, n, micro):
        sl = slice(lo, min(lo + micro, n))
        public = edge_reports(comp, subset(full, sl))
        answer = model.actions(model.encode(public), torch.from_numpy(selected[sl]).to(dev))
        legal = torch.from_numpy(eligible[sl]).to(dev)
        assert torch.equal(answer["legal"], legal)
        loss = action_loss(
            answer["component_delta"][..., 0], torch.from_numpy(target[sl]).to(dev), legal
        )
        weight = len(selected[sl]) / n
        (loss * weight).backward()
        total += float(loss.detach()) * weight
    gauge_gradients(model)
    gauge_gradients(comp)
    cg = float(
        torch.stack([p.grad.square().sum() for p in comp.parameters() if p.grad is not None])
        .sum()
        .sqrt()
    )
    norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
    opt.step()
    return dict(action_distribution_KL=total, compressor_gradient_norm=cg, gradient_norm=norm)


# Both sensing models use set_loss.
# Train on device labels first, then freeze the small model and use area labels.
# Finally freeze both sensing models and update the agent and summary generator.


def sensing_optimizer(model):
    """Paper schedule for effective batch sizes of 2048 (small) and 1024 (large)."""
    if isinstance(model, SmallModel):
        peak, steps = 1e-4, 141
    elif isinstance(model, LargeModel):
        peak, steps = 2e-4, 72
    else:
        raise TypeError("Expected the local or central sensing model")
    opt = torch.optim.AdamW(model.parameters(), lr=peak, weight_decay=1e-4)
    return opt, peak, steps


def sensing_lr(peak, steps, updates):
    """Warm up for two epochs, then apply cosine decay. Updates start at zero."""
    if updates < 2 * steps:
        return peak * (updates + 1) / (2 * steps)
    fraction = (updates - 2 * steps) / max(1, 100 * steps - 1 - 2 * steps)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * fraction)))


def sensing_train_step(model, opt, batches, lr):
    """Accumulate gradients over (inputs, target, valid) microbatches on one device."""
    for group in opt.param_groups:
        group["lr"] = lr
    opt.zero_grad(set_to_none=True)
    batches = list(batches)
    n = sum(len(target) for _, target, _ in batches)
    if n == 0:
        raise ValueError("Empty sensing batch")
    total = 0.0
    for inputs, target, valid in batches:
        if isinstance(model, SmallModel):
            pred = model.training_prediction(inputs)
        else:
            pred, _ = model(**inputs, selected=inputs["available"])
        loss = set_loss(pred, target, valid)["loss"]
        weight = len(target) / n
        (loss * weight).backward()
        total += float(loss.detach()) * weight
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return total


def agent_optimizer(model, comp):
    params = [*model.parameters(), *comp.parameters()]
    opt = torch.optim.Adam(params, lr=3e-4, eps=1e-6, foreach=False, weight_decay=0.0)
    return opt


def train_agent_batch(model, comp, fuser, opt, d, take, rng, epoch):
    """Use cached features, geometry and labels indexed by observation ID."""
    device = next(model.parameters()).device
    reg = dict(feedback_owners=32, fusion_micro=128)
    lr = 3e-5 + (3e-4 - 3e-5) * 0.5 * (1 + math.cos(math.pi * (epoch - 1) / 99))
    for group in opt.param_groups:
        group["lr"] = lr
    selected, eligible, targets, _ = measured_batch(
        reg, fuser, d, take, rng, device, cached=True
    )
    params = [*model.parameters(), *comp.parameters()]
    return _agent_update(
        model, comp, params, opt, packet(d, take), selected, eligible, targets, micro=128
    )
