"""Shared device model for feature extraction and independent target prediction."""

import math

import torch
from torch import nn

from .encoder import ChannelEncoder, exact_gelu, samples


OBSERVABLE_FIELDS = frozenset(("channel", "sampling", "source_position", "source_yaw"))


def pose_code(position, yaw, batch, device):
    if (
        position.shape != (batch, 3)
        or yaw.shape != (batch,)
        or any(
            v.device != device or v.dtype != torch.float32 or not v.isfinite().all()
            for v in (position, yaw)
        )
    ):
        raise ValueError("Finite known station/request pose, float32 on the feature device")
    return torch.cat((position / 500.0, yaw.sin()[:, None], yaw.cos()[:, None]), -1)


def decode_set(raw, position, yaw):
    """Rotate predicted offsets in units of 100 m into global coordinates."""
    offset = raw[..., :3] * 100.0
    co, si = yaw.cos()[:, None], yaw.sin()[:, None]
    world = position[:, None] + torch.stack(
        (
            co * offset[..., 0] - si * offset[..., 1],
            si * offset[..., 0] + co * offset[..., 1],
            offset[..., 2],
        ),
        -1,
    )
    return dict(
        predicted_world=world,
        object_logits=raw[..., 3],
        candidate_present=torch.ones(raw.shape[:2], device=raw.device, dtype=torch.bool),
    )


def set_head(width):
    head = nn.Sequential(
        nn.Linear(width, 128), nn.GELU(), nn.LayerNorm(128), nn.Linear(128, 4)
    )
    with torch.no_grad():
        head[-1].bias[3] = math.log(2.0 / 14.0)
    return head


class SmallModel(nn.Module):
    """Share 64 feature queries and 16 separate detection queries across devices."""

    upload_tokens = tokens = 64
    width = 128
    detection_queries = 16

    def __init__(self):
        super().__init__()
        self.encoder = ChannelEncoder()
        self.pose = nn.Sequential(
            nn.Linear(5, self.width), nn.GELU(), nn.Linear(self.width, self.width)
        )
        self.memory_norm = nn.LayerNorm(self.width)
        # Follow the original initialization order to preserve seeded parameters.
        self.queries = nn.Embedding(16, self.width)
        layer = nn.TransformerDecoderLayer(
            self.width,
            4,
            256,
            dropout=0.0,
            activation=exact_gelu,
            batch_first=True,
            norm_first=True,
        )
        self.resampler = nn.TransformerDecoder(layer, 2, norm=nn.LayerNorm(self.width))
        self.local_head = set_head(self.width)
        self.detection_query = nn.Embedding(self.detection_queries, self.width)
        layer = nn.TransformerDecoderLayer(
            self.width,
            4,
            256,
            dropout=0.0,
            activation=exact_gelu,
            batch_first=True,
            norm_first=True,
        )
        self.readout = nn.TransformerDecoder(layer, 1, norm=nn.LayerNorm(self.width))
        # Only the final 64 feature queries are registered in the state dictionary.
        self.queries = nn.Embedding(64, 128)

    def upload(self, observation):
        if set(observation) != OBSERVABLE_FIELDS:
            raise ValueError("Own native CSI, sampling and known station pose only")
        xs = samples(observation["channel"])
        b = len(xs)
        code = pose_code(
            observation["source_position"], observation["source_yaw"], b, xs[0].device
        )
        memory, padding, _ = self.encoder(observation["channel"], observation["sampling"])
        memory = self.memory_norm(memory + self.pose(code)[:, None])
        features = self.resampler(
            self.queries.weight[None].expand(b, -1, -1),
            memory,
            memory_key_padding_mask=padding if padding.any() else None,
        )
        if features.shape != (b, 64, 128) or not features.isfinite().all():
            raise FloatingPointError("Finite 64x128 learned feature matrix required")
        return features

    forward = upload

    def local_prediction(self, features, position, yaw):
        if features.ndim != 3 or features.shape[1:] != (self.upload_tokens, self.width):
            raise ValueError("Expected [B,64,128] features")
        code = pose_code(position, yaw, len(features), features.device)
        queries = (
            self.detection_query.weight[None].expand(len(features), -1, -1)
            + self.pose(code)[:, None]
        )
        states = self.readout(queries, features)
        return decode_set(self.local_head(states), position, yaw)

    def training_prediction(self, observation):
        features = self.upload(observation)
        return self.local_prediction(
            features, observation["source_position"], observation["source_yaw"]
        )
