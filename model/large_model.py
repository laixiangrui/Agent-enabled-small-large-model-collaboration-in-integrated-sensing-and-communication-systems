"""Fuse selected device features with queries conditioned on the requested area."""

import torch
from torch import nn

from .encoder import exact_gelu


class LargeModel(nn.Module):
    upload_tokens = 64
    detection_queries = 16
    width = 512

    def __init__(self):
        super().__init__()
        d = self.width
        self.projection = nn.Sequential(nn.Linear(128, d), nn.GELU(), nn.LayerNorm(d))
        self.geometry = nn.Sequential(nn.Linear(5, d), nn.GELU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(
            d, 8, 2048, dropout=0.0, activation=exact_gelu, batch_first=True, norm_first=True
        )
        self.station_encoder = nn.TransformerEncoder(
            layer, 2, norm=nn.LayerNorm(d), enable_nested_tensor=False
        )
        self.queries = nn.Embedding(self.detection_queries, d)
        layer = nn.TransformerDecoderLayer(
            d, 8, 2048, dropout=0.0, activation=exact_gelu, batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(layer, 4, norm=nn.LayerNorm(d))
        self.output = nn.Sequential(
            nn.Linear(d, 256), nn.GELU(), nn.LayerNorm(256), nn.Linear(256, 4)
        )

    def pose(self, position, yaw):
        dtype = self.queries.weight.dtype
        p = position.to(dtype)
        y = yaw.to(dtype)
        return torch.cat((p / 500.0, y.sin()[..., None], y.cos()[..., None]), -1)

    def forward(self, features, available, request, station_position, station_yaw, selected):
        # Group requests by device count. Each selected device provides 64 tokens.
        if (
            features.ndim != 4
            or features.shape[1:] != (12, 64, 128)
            or features.dtype != torch.float32
            or not features.isfinite().all()
        ):
            raise ValueError("Finite FP32[B,12,64,128] complete uploaded matrices")
        b, s = features.shape[:2]
        dev = features.device
        if (
            b < 1
            or available.shape != (b, s)
            or available.dtype != torch.bool
            or available.device != dev
        ):
            raise ValueError("Public physical station availability")
        if set(request) != {"position", "yaw", "station_index"}:
            raise ValueError("Known request region only")
        idx = request["station_index"]
        rp = request["position"]
        ry = request["yaw"]
        if (
            idx.shape != (b,)
            or idx.dtype != torch.long
            or idx.device != dev
            or (idx < 0).any()
            or (idx >= s).any()
        ):
            raise ValueError("Public request station index")
        for value, shape in (
            (rp, (b, 3)),
            (ry, (b,)),
            (station_position, (b, s, 3)),
            (station_yaw, (b, s)),
        ):
            if (
                value.shape != shape
                or value.dtype != torch.float32
                or value.device != dev
                or not value.isfinite().all()
            ):
                raise ValueError("Finite known FP32 station/request geometry")
        rr = torch.arange(b, device=dev)
        if not torch.equal(station_position[rr, idx], rp) or not torch.equal(
            station_yaw[rr, idx], ry
        ):
            raise ValueError("Request region must match its public station pose")
        if (
            selected.shape != (b, s)
            or selected.dtype != torch.bool
            or selected.device != dev
            or (selected & ~available).any()
            or not selected[rr, idx].all()
        ):
            raise ValueError("Actual selected available stations include request")
        counts = selected.sum(1)
        world = []
        logits = []
        owners = []
        groups = []
        dtype = self.queries.weight.dtype
        for k in counts.unique(sorted=True).tolist():
            rows = (counts == k).nonzero(as_tuple=True)[0]
            ids = selected[rows].nonzero(as_tuple=True)[1].reshape(len(rows), k)
            # Project and encode only the selected devices.
            chosen = features[rows[:, None], ids].to(dtype)
            geometry = self.geometry(
                self.pose(
                    station_position[rows[:, None], ids], station_yaw[rows[:, None], ids]
                )
            )
            tokens = self.projection(chosen) + geometry[:, :, None]
            memory = self.station_encoder(tokens.reshape(len(rows) * k, 64, 512)).reshape(
                len(rows), 64 * k, 512
            )
            query = (
                self.queries.weight[None]
                + self.geometry(self.pose(rp[rows], ry[rows]))[:, None]
            )
            raw = self.output(self.decoder(query, memory))
            offset = 100.0 * raw[..., :3]
            yaw = ry[rows].to(dtype)
            co, si = yaw.cos()[:, None], yaw.sin()[:, None]
            w = rp[rows, None].to(dtype) + torch.stack(
                (
                    co * offset[..., 0] - si * offset[..., 1],
                    si * offset[..., 0] + co * offset[..., 1],
                    offset[..., 2],
                ),
                -1,
            )
            world.append(w)
            logits.append(raw[..., 3])
            owners.append(rows)
            groups.append(dict(stations=k, rows=len(rows), tokens_per_request=64 * k))
        order = torch.cat(owners).argsort()
        positions, scores = torch.cat(world)[order], torch.cat(logits)[order]
        return dict(
            predicted_world=positions,
            object_logits=scores,
            candidate_present=torch.ones_like(scores, dtype=torch.bool),
        ), dict(
            selected_stations=counts,
            heavy_tokens_per_request=64 * counts,
            exact_K_groups=groups,
            whole_station_padding=False,
            executed_team_outcomes=b,
            upload_tokens_per_station=64,
            output_detection_queries=16,
            station_encoder_calls_tokens=int(64 * counts.sum()),
            global_all_token_self_attention=False,
        )
