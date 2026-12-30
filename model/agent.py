"""Encode summaries once and score device additions and removals for each set."""

import torch
from torch import nn
from torch.nn import functional as F

from .encoder import exact_gelu
from .packets import require


PUBLIC_FIELDS = frozenset(
    ("features", "available", "request", "station_position", "station_yaw")
)
REQUEST_FIELDS = frozenset(("position", "yaw", "station_index"))
STATIONS, REPORT_TOKENS, TOKEN_WIDTH = 12, 2, 128
WIDTH, FF, LAYERS, HEADS = 256, 512, 2, 8


def _validate_packet(packet, tokens):
    if not isinstance(packet, dict) or set(packet) != PUBLIC_FIELDS:
        raise ValueError("Exactly report/features, availability and known geometry")
    x, av, request = packet["features"], packet["available"], packet["request"]
    if (
        not isinstance(x, torch.Tensor)
        or x.ndim != 4
        or x.shape[1:] != (STATIONS, tokens, TOKEN_WIDTH)
        or x.dtype != torch.float32
        or not bool(x.isfinite().all())
    ):
        raise ValueError("Finite FP32[B,12,tokens,128] with the stated token count")
    b, dev = len(x), x.device
    if (
        b < 1
        or not isinstance(av, torch.Tensor)
        or av.shape != (b, STATIONS)
        or av.dtype != torch.bool
        or av.device != dev
    ):
        raise ValueError("Physical availability matches the public batch")
    if not isinstance(request, dict) or set(request) != REQUEST_FIELDS:
        raise ValueError("Only position, yaw and requesting-station index")
    anchor = request["station_index"]
    if (
        not isinstance(anchor, torch.Tensor)
        or anchor.shape != (b,)
        or anchor.dtype != torch.long
        or anchor.device != dev
        or bool(((anchor < 0) | (anchor >= 3)).any())
    ):
        raise ValueError("Existing requesting regions 1/2/3 only")
    for value, shape in (
        (packet["station_position"], (b, STATIONS, 3)),
        (packet["station_yaw"], (b, STATIONS)),
        (request["position"], (b, 3)),
        (request["yaw"], (b,)),
    ):
        if (
            not isinstance(value, torch.Tensor)
            or value.shape != shape
            or value.dtype != torch.float32
            or value.device != dev
            or not bool(value.isfinite().all())
        ):
            raise ValueError("Finite known FP32 station and request geometry")
    rows = torch.arange(b, device=dev)
    if (
        not bool(av[rows, anchor].all())
        or not torch.equal(packet["station_position"][rows, anchor], request["position"])
        or not torch.equal(packet["station_yaw"][rows, anchor], request["yaw"])
    ):
        raise ValueError("An available requester matches its public station pose")
    return b


def validate_summary_public(public):
    """Check the two summaries per device, availability mask and public geometry."""
    return _validate_packet(public, REPORT_TOKENS)


class CooperationAgent(nn.Module):
    """Cache the summaries, then predict cost changes after each update to the set."""

    def __init__(self):
        super().__init__()
        d = WIDTH
        self.input = nn.Sequential(nn.Linear(128, d), nn.LayerNorm(d))
        self.pose = nn.Sequential(nn.Linear(5, d), nn.GELU(), nn.Linear(d, d))
        self.request_mark = nn.Linear(1, d, bias=False)
        layer = nn.TransformerEncoderLayer(
            d,
            HEADS,
            FF,
            dropout=0.0,
            activation=exact_gelu,
            batch_first=True,
            norm_first=True,
        )
        self.context = nn.TransformerEncoder(
            layer, LAYERS, norm=nn.LayerNorm(d), enable_nested_tensor=False
        )
        self.selected_flag = nn.Embedding(2, d)
        layer2 = nn.TransformerEncoderLayer(
            d,
            HEADS,
            FF,
            dropout=0.0,
            activation=exact_gelu,
            batch_first=True,
            norm_first=True,
        )
        self.team_context = nn.TransformerEncoder(
            layer2, LAYERS, norm=nn.LayerNorm(d), enable_nested_tensor=False
        )
        self.team_norm = nn.LayerNorm(d)
        self.station_pool = nn.Linear(d, 1, bias=False)
        self.member_output = nn.Sequential(
            nn.Linear(4 * d + 2, d), nn.GELU(), nn.Linear(d, 3)
        )
        # Keep the original initialization order. The final head returns one scalar per device.
        self.member_output[-1] = nn.Linear(WIDTH, 1)

    def encode(self, public):
        validate_summary_public(public)
        x, av, rq = public["features"], public["available"], public["request"]
        n = len(x)
        anchor = F.one_hot(rq["station_index"], 12).bool()
        relative = (public["station_position"] - rq["position"][:, None]) / 500.0
        angle = public["station_yaw"] - rq["yaw"][:, None]
        code = self.pose(
            torch.cat((relative, angle.sin()[..., None], angle.cos()[..., None]), -1)
        )
        raw = (
            self.input(x.masked_fill(~av[:, :, None, None], 0.0))
            + (code + self.request_mark(anchor[..., None].to(x)))[:, :, None]
        )
        raw = raw.masked_fill(~av[:, :, None, None], 0.0).reshape(n, 24, WIDTH)
        padding = (~av)[:, :, None].expand(-1, -1, 2).reshape(n, 24)
        memory = self.context(raw, src_key_padding_mask=padding).masked_fill(
            padding[..., None], 0.0
        )
        return dict(memory=memory, available=av, anchor=anchor)

    def actions(self, encoded, selected):
        """Each available partner can be added or removed according to its membership."""
        require(
            set(encoded) == {"memory", "available", "anchor"},
            "Own public summary encoding only",
        )
        memory, av, anchor = (encoded[k] for k in ("memory", "available", "anchor"))
        n = len(av)
        require(
            selected.dtype == torch.bool
            and selected.shape == av.shape
            and not (selected & ~av).any()
            and (selected & anchor).eq(anchor).all(),
            "Available team retains requester",
        )
        padding = (~av)[:, :, None].expand(-1, -1, 2).reshape(n, 24)
        flags = (
            self.selected_flag(selected.long())[:, :, None]
            .expand(-1, -1, 2, -1)
            .reshape(n, 24, WIDTH)
        )
        state = (memory + flags).masked_fill(padding[..., None], 0.0)
        state = self.team_context(state, src_key_padding_mask=padding)
        tokens = self.team_norm(state).reshape(n, 12, 2, WIDTH)
        weights = self.station_pool(tokens).softmax(2)
        station = (weights * tokens).sum(2)
        request = station[anchor].reshape(n, 1, WIDTH).expand(-1, 12, -1)
        count = (
            torch.stack((selected.sum(1) / 12.0, av.sum(1) / 12.0), -1)
            .to(station)[:, None]
            .expand(-1, 12, -1)
        )
        delta = self.member_output(
            torch.cat((station, request, station - request, station * request, count), -1)
        )
        legal = av & ~anchor
        delta = delta.masked_fill(~legal[..., None], 0.0)
        assert delta.shape == (n, 12, 1)
        return dict(
            component_delta=delta,
            utility=delta[..., 0],
            legal=legal,
            STOP_component_delta=delta.new_zeros(n, 1),
        )

    def forward(self, public, selected):
        return self.actions(self.encode(public), selected)
