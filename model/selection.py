"""Iterative device selection with a computation penalty and a stop action."""

import numpy as np
import torch

from .agent import FF, LAYERS, WIDTH
from .packets import require


def attention(q, n, d):
    return 4 * (q + n) * d * d + 4 * q * n * d


def decoder(q, n, d, ff):
    return attention(q, q, d) + attention(q, n, d) + 4 * q * d * ff


def reporter_work(stations):
    e = 128
    per = 2 * (5 * e + e * e) + decoder(2, 64, e, 256)
    return per * np.asarray(stations)


def matrix_terms():
    """Matrix FLOPs for encoding the summaries once and evaluating one decision."""
    s, d, ff = 24, WIDTH, FF
    layer = 8 * s * d * d + 4 * s * s * d + 4 * s * d * ff
    encode = 2 * (s * 128 * d + 12 * (5 * d + d * d) + 12 * d) + LAYERS * layer
    decision = LAYERS * layer + 2 * s * d + 2 * 12 * 2 * d + 2 * 12 * ((4 * d + 2) * d + d)
    return dict(encode=encode, decision=decision)


@torch.no_grad()
def rollout(model, public, price, *, horizon=16):
    """Actions 0 through 11 toggle devices. STOP is 12 and unused entries are -1."""
    require(
        price >= 0 and horizon == 16, "Fixed 16 decision horizon and nonnegative public price"
    )
    enc = model.encode(public)
    av = enc["available"].cpu().numpy()
    anchor = enc["anchor"].cpu().numpy()
    # Start at the requested device and encode visited sets as bit masks.
    n = len(av)
    bits = 1 << np.arange(12)
    code = (anchor * bits).sum(1)
    seen = [{int(c)} for c in code]
    alive = np.ones(n, bool)
    steps = np.zeros(n, np.int64)
    forced = np.zeros(n, bool)
    actions = np.full((n, 17), -1, np.int64)
    history = np.full((n, 17), -1, np.int64)
    history[:, 0] = code
    # Fusion FLOPs include one fixed term and a marginal cost per device.
    full = 476615680 + av.sum(1) * 1107825664
    terms = matrix_terms()
    for t in range(horizon):
        rows = np.flatnonzero(alive)
        if not len(rows):
            break
        part = {k: v[torch.from_numpy(rows).to(v.device)] for k, v in enc.items()}
        selected = torch.from_numpy(
            ((code[rows, None] >> np.arange(12)) & 1).astype(bool)
        ).to(public["features"].device)
        answer = model.actions(part, selected)
        delta = answer["component_delta"].cpu().numpy().astype(np.float64).sum(-1)
        legal = answer["legal"].cpu().numpy()
        for r, i in enumerate(rows):
            steps[i] += 1
            best = 0.0
            choice = 12
            for b in np.flatnonzero(legal[r]):
                child = int(code[i] ^ bits[b])
                if child in seen[i]:
                    continue
                sign = -1 if code[i] & bits[b] else 1
                # The last action cannot trigger another evaluation.
                future = terms["decision"] if t + 1 < horizon else 0
                utility = (
                    float(delta[r, b]) + float(price) * (future + sign * 1107825664) / full[i]
                )
                if utility < best:
                    best, choice = utility, int(b)
            actions[i, t] = choice
            if choice == 12:
                alive[i] = False
            else:
                code[i] ^= bits[choice]
                seen[i].add(int(code[i]))
            history[i, t + 1] = code[i]
    forced[alive] = True
    actions[alive, 16] = 12
    selected = ((code[:, None] >> np.arange(12)) & 1).astype(bool)
    assert not (selected & ~av).any() and not (anchor & ~selected).any()
    agent = terms["encode"] + steps * terms["decision"]
    total = reporter_work(av.sum(1)) + agent + 476615680 + selected.sum(1) * 1107825664
    return dict(
        members=selected,
        actions=actions,
        visited_set_codes=history,
        decision_calls=steps,
        member_predictions=12 * steps,
        forced_STOP=forced,
        Agent_matrix_FLOPs=agent,
        work_ratio=total / full,
    )
