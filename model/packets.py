"""Assemble observations into per-request batches without using target labels."""

import numpy as np
import torch


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def copy_rows(public, index, device="cpu"):
    return {
        key: (
            copy_rows(value, index, device)
            if isinstance(value, dict)
            else value[index].detach().clone().to(device)
        )
        for key, value in public.items()
    }


def packet(data, indices, device="cpu"):
    """Group observations by scene and request. Mask missing devices."""
    requests = data["request_ids"][indices]
    ids = data["observation_ids"]
    wanted = requests[:, None] // 12 * 12 + np.arange(12)
    at = np.searchsorted(ids, wanted)
    safe = np.minimum(at, len(ids) - 1)
    av = (at < len(ids)) & (ids[safe] == wanted)
    n = len(requests)
    feature = np.zeros((n, 12, 64, 128), np.float32)
    pos = np.zeros((n, 12, 3), np.float32)
    yaw = np.zeros((n, 12), np.float32)
    feature[av] = data["values"][safe[av]]
    pos[av] = data["position"][safe[av]]
    yaw[av] = data["yaw"][safe[av]]
    role = requests % 12
    rr = np.arange(n)
    if not av[rr, role].all():
        raise ValueError("Each requested device needs an observation in the same scene")
    return dict(
        features=torch.from_numpy(feature).to(device),
        available=torch.from_numpy(av).to(device),
        station_position=torch.from_numpy(pos).to(device),
        station_yaw=torch.from_numpy(yaw).to(device),
        request=dict(
            station_index=torch.from_numpy(role).to(device),
            position=torch.from_numpy(pos[rr, role].copy()).to(device),
            yaw=torch.from_numpy(yaw[rr, role].copy()).to(device),
        ),
    )


def subset(value, rows):
    return (
        {k: subset(v, rows) for k, v in value.items()}
        if isinstance(value, dict)
        else value[rows]
    )
