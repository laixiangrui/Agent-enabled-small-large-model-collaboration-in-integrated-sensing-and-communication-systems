"""Compress the feature matrix of each available device into two summary tokens."""

import torch
from torch import nn

from .encoder import exact_gelu
from .packets import copy_rows, require


class SummaryGenerator(nn.Module):
    """Map a full feature matrix to two learned summaries using the local device pose."""

    def __init__(self):
        super().__init__()
        self.pose = nn.Sequential(nn.Linear(5, 128), nn.GELU(), nn.Linear(128, 128))
        self.detection_query = nn.Embedding(2, 128)
        layer = nn.TransformerDecoderLayer(
            128, 4, 256, dropout=0.0, activation=exact_gelu, batch_first=True, norm_first=True
        )
        self.readout = nn.TransformerDecoder(layer, 1, norm=nn.LayerNorm(128))

    def forward(self, features, position, yaw):
        if (
            features.ndim != 3
            or features.shape[1:] != (64, 128)
            or features.dtype != torch.float32
        ):
            raise ValueError("Expected [B,64,128] FP32 device features")
        code = torch.cat((position / 500.0, yaw.sin()[:, None], yaw.cos()[:, None]), -1)
        query = self.detection_query.weight[None] + self.pose(code)[:, None]
        return self.readout(query, features)


def edge_reports(compressor, full_cpu, *, micro=2048):
    """Compress available observations on the device side and expose only summaries."""
    require(
        set(full_cpu)
        == {"features", "available", "station_position", "station_yaw", "request"},
        "Own features plus public metadata",
    )
    x = full_cpu["features"]
    available = full_cpu["available"]
    n = len(x)
    dev = next(compressor.parameters()).device
    require(
        x.device.type == "cpu" and x.shape == (n, 12, 64, 128) and not x.requires_grad,
        "Frozen full 64 stays in CPU edge bank",
    )
    live = available.reshape(-1).nonzero(as_tuple=True)[0]
    values = []
    for lo in range(0, len(live), micro):
        ids = live[lo : lo + micro]
        values.append(
            compressor(
                x.reshape(n * 12, 64, 128)[ids].to(dev),
                full_cpu["station_position"].reshape(n * 12, 3)[ids].to(dev),
                full_cpu["station_yaw"].reshape(n * 12)[ids].to(dev),
            )
        )
    result = torch.zeros(n * 12, 2, 128, device=dev).index_copy(
        0, live.to(dev), torch.cat(values)
    )
    public = {
        k: (
            copy_rows(v, slice(None), dev)
            if isinstance(v, dict)
            else v.detach().clone().to(dev)
        )
        for k, v in full_cpu.items()
        if k != "features"
    }
    public["features"] = result.reshape(n, 12, 2, 128)
    require(
        public["features"].shape == (n, 12, 2, 128),
        "Exactly two learned station summaries, no confidence or slot fields",
    )
    return public
