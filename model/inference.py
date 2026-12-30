"""Construct the model and serve multiple area requests from a batch of observations."""

from typing import NamedTuple

import numpy as np
import torch

from .agent import CooperationAgent
from .large_model import LargeModel
from .packets import copy_rows, packet
from .selection import rollout
from .small_model import SmallModel
from .summary import SummaryGenerator, edge_reports


class Models(NamedTuple):
    """The four parameter groups used by the joint inference path."""

    small: SmallModel
    large: LargeModel
    agent: CooperationAgent
    summary: SummaryGenerator


def build_models(device="cpu") -> Models:
    """Construct trainable modules without loading data or weights."""
    return Models(
        small=SmallModel().to(device),
        large=LargeModel().to(device),
        agent=CooperationAgent().to(device),
        summary=SummaryGenerator().to(device),
    )


def load_models(*, small, large, agent, device="cpu") -> Models:
    """Load the two sensing checkpoints and the joint agent/summary checkpoint."""
    models = build_models()

    def read(path):
        return torch.load(path, map_location="cpu", weights_only=True)

    for net, path in ((models.small, small), (models.large, large)):
        state = read(path)
        net.load_state_dict(state.get("state_dict", state), strict=True)
    policy = read(agent)
    models.agent.load_state_dict(policy["model"], strict=True)
    models.summary.load_state_dict(policy["compressor"], strict=True)
    for net in models:
        net.to(device).eval().requires_grad_(False)
    return models


@torch.inference_mode()
def infer_requests(models, observation, observation_ids, request_ids, price=0.25):
    """Perform local sensing, device selection and fusion for a batch of requests.

    Put the observation tensors on the same device as the model.
    channel holds [B, 2, T, N, P] or B individual [2, T, N, P] tensors.
    sampling holds per-observation times_s, frequency_hz and port_ids.
    source_position has shape [B, 3] in metres and source_yaw is [B] in radians.
    Use strictly increasing observation IDs with 12 slots per scene.
    Request IDs must refer to available observations in the first three slots.
    """
    small, fuser, agent, compressor = models
    dev = next(agent.parameters()).device
    ids = np.asarray(observation_ids, dtype=np.int64)
    req = np.asarray(request_ids, dtype=np.int64)
    if ids.ndim != 1 or len(ids) != len(observation["channel"]) or np.any(np.diff(ids) <= 0):
        raise ValueError("Expected one increasing observation ID per device")
    if req.ndim != 1 or not len(req) or not np.isin(req, ids).all() or (req % 12 >= 3).any():
        raise ValueError("Request IDs must identify available requesting devices")

    # Reuse the same local features across all requests for each scene.
    pos, yaw = observation["source_position"], observation["source_yaw"]
    features = small.upload(observation)
    local = small.local_prediction(features, pos, yaw)
    data = dict(
        observation_ids=ids,
        request_ids=req,
        values=features.cpu().numpy(),
        position=pos.cpu().numpy(),
        yaw=yaw.cpu().numpy(),
    )
    full = packet(data, np.arange(len(req)))

    # The agent sees summaries. The large model encodes only the final set.
    public = edge_reports(compressor, full)
    choice = rollout(agent, public, price)
    selected = torch.from_numpy(choice["members"]).to(dev)
    fusion = copy_rows(full, slice(None), dev)
    pred, _ = fuser(**fusion, selected=selected)
    keep = pred["object_logits"] >= 0
    positions = [xyz[mask] for xyz, mask in zip(pred["predicted_world"], keep)]
    return dict(
        local=local,
        selection=choice,
        prediction=pred,
        target_count=keep.sum(1),
        target_positions=positions,
    )
