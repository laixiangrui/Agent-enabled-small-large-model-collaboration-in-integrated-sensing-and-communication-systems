"""Delay-domain preprocessing and Transformer encoding for variable channel shapes."""

import math
from collections.abc import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


# Patch size along the delay axis and the two antenna-port pair axes.
PATCH = (2, 16, 16)
SAMPLING_FIELDS = {"times_s", "frequency_hz", "port_ids"}


def exact_gelu(value):
    return F.gelu(value, approximate="none")


def samples(channels):
    if isinstance(channels, torch.Tensor):
        if channels.ndim != 5:
            raise ValueError("Batch [B,2,T,F,P] required")
        result = list(channels.unbind(0))
    elif isinstance(channels, Sequence):
        result = list(channels)
    else:
        raise ValueError("Tensor batch or sequence of native observations")
    if not result:
        raise ValueError("Nonempty batch required")
    for x in result:
        if x.ndim != 4 or x.shape[0] != 2 or min(x.shape[1:]) < 1 or x.shape[2] < 2:
            raise ValueError("Real/imag CSI [2,T,F>=2,P] required")
        if x.dtype != torch.float32 or not torch.isfinite(x).all():
            raise ValueError("Finite float32 CSI required")
        if x.device != result[0].device:
            raise ValueError("One batch device")
    return result


def sampling_axes(info, x):
    if set(info) != SAMPLING_FIELDS:
        raise ValueError("Known receiver axes only; no labels or true target count")
    values = []
    for key, size in zip(("times_s", "frequency_hz", "port_ids"), x.shape[1:]):
        axis = torch.as_tensor(info[key], device=x.device, dtype=torch.float64)
        if axis.shape != (size,) or not torch.isfinite(axis).all():
            raise ValueError("One finite sampling coordinate per native sample")
        if len(axis) > 1 and not (axis.diff() > 0).all():
            raise ValueError("Strictly increasing receiver axes required")
        values.append(axis)
    times, freq, ports = values
    step = freq.diff()
    spacing = step.mean()
    if not torch.allclose(step, spacing.expand_as(step), rtol=1e-6, atol=1e-3):
        raise ValueError("The IFFT input requires uniformly spaced subcarriers")
    return times, freq, ports, spacing


def delay_covariance(channel, info):
    """Compute a P by P correlation matrix per delay after a 2N-point IFFT."""
    if channel.ndim != 5 or channel.shape[1] != 2 or channel.shape[3] < 2:
        raise ValueError("Native real/imag [B,2,T,F>=2,P]")
    sampling_axes(info, channel[0])
    h = torch.complex(channel[:, 0], channel[:, 1])
    b, t, f, p = h.shape
    n = 2 * f
    signed = torch.arange(f, device=h.device) - f // 2
    spectrum = h.new_zeros((b, t, n, p)).index_copy(2, signed.remainder(n), h)
    delay = torch.fft.ifft(spectrum, n=n, dim=2, norm="ortho").permute(0, 2, 3, 1)
    return (delay @ delay.conj().transpose(-1, -2)) / t


def delay_fields(channel, info):
    """Normalize by the trace and retain the relative energy at each delay."""
    cov = delay_covariance(channel, info)
    p = channel.shape[-1]
    trace = cov.diagonal(dim1=-2, dim2=-1).real.sum(-1)
    mean = trace.mean(1, keepdim=True)
    normalized = cov / (trace + 0.01 * mean).clamp_min(1e-12)[..., None, None] * (p / 16.0)
    energy = torch.log1p(trace / mean.clamp_min(1e-12))
    return torch.stack((normalized.real, normalized.imag), 1), energy


def block_means(axis, block):
    n = len(axis)
    grid = (n + block - 1) // block
    at = torch.arange(grid * block, device=axis.device).reshape(grid, block)
    valid = at < n
    value = axis[at.clamp(max=n - 1)]
    return (value * valid).sum(1) / valid.sum(1), valid.double().mean(1)


def delay_patch_coordinates(info, x):
    """Append patch energy to the 35 spatial and sampling coordinates downstream."""
    times, freq, ports, spacing = sampling_axes(info, x)
    delay = torch.arange(2 * len(freq), device=x.device, dtype=torch.float64) / (
        2 * len(freq) * spacing
    )
    centers = []
    fractions = []
    for axis, block in zip((delay, ports, ports), PATCH):
        center, fraction = block_means(axis, block)
        centers.append(center)
        fractions.append(fraction)
    grid = torch.meshgrid(
        *(torch.arange(len(v), device=x.device) for v in centers), indexing="ij"
    )
    d, p, q = [v[i] for v, i in zip(centers, grid)]
    valid = [v[i] for v, i in zip(fractions, grid)]
    dt = (
        (times[-1] - times[0]) / max(len(times) - 1, 1)
        if len(times) > 1
        else times.new_tensor(0.0002)
    )

    def const(value):
        return torch.ones_like(d) * value

    raw = torch.stack(
        (
            d * 120000.0,
            p / 32.0,
            q / 32.0,
            const(torch.log(dt / 0.0002)),
            const(torch.log(spacing / 120000.0)),
            const(math.log(len(times) / 16.0)),
            const(math.log(len(ports) / 16.0)),
            *valid,
            const(freq.mean() / 7680000.0),
        ),
        -1,
    ).float()
    phase = raw[..., :3, None] * raw.new_tensor([1.0, 2.0, 4.0, 8.0]) * math.pi
    return torch.cat((raw, phase.sin().flatten(-2), phase.cos().flatten(-2)), -1)


def patch_rows(x):
    """Flatten the real and imaginary channels of each 2 x 16 x 16 patch."""
    b, c, d, p, q = x.shape
    return (
        x.reshape(b, c, d // 2, 2, p // 16, 16, q // 16, 16)
        .permute(0, 2, 4, 6, 1, 3, 5, 7)
        .reshape(b, -1, 1024)
    )


def equal_sampling(first, other):
    if first is other:
        return True
    if set(first) != set(other):
        return False
    for key in first:
        a, b = first[key], other[key]
        if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
            if not (
                isinstance(a, torch.Tensor)
                and isinstance(b, torch.Tensor)
                and torch.equal(a, b)
            ):
                return False
        elif not np.array_equal(a, b):
            return False
    return True


def pad_channels(channels, patch):
    """Pad mixed configurations while retaining incomplete boundary patches."""
    if isinstance(channels, torch.Tensor):
        if channels.ndim != 5:
            raise ValueError("CSI batch must have shape [B,2,2N,P,P]")
        channels = tuple(channels.unbind(0))
    elif isinstance(channels, Sequence):
        channels = tuple(channels)
    else:
        raise ValueError("Expected a CSI batch or sequence of CSI tensors")
    if not channels:
        raise ValueError("Empty CSI batch")
    first = channels[0]
    if not isinstance(first, torch.Tensor):
        raise ValueError("CSI inputs must be tensors")
    for x in channels:
        if not isinstance(x, torch.Tensor) or x.ndim != 4 or x.shape[0] != 2:
            raise ValueError("Each CSI observation must have shape [2,2N,P,P]")
        if min(x.shape[1:]) <= 0 or not x.is_floating_point():
            raise ValueError(
                "Positive CSI dimensions and floating real/imag channels required"
            )
        if x.device != first.device or x.dtype != first.dtype:
            raise ValueError("Batch members must share a device and dtype")
        if not torch.isfinite(x).all():
            raise ValueError("CSI contains nonfinite values")
    grids = tuple(
        tuple((n + k - 1) // k for n, k in zip(x.shape[1:], patch)) for x in channels
    )
    maximum = tuple(max(g[axis] for g in grids) for axis in range(3))
    sizes = tuple(n * k for n, k in zip(maximum, patch))
    batch = torch.stack(
        [
            F.pad(
                x,
                (
                    0,
                    sizes[2] - x.shape[3],
                    0,
                    sizes[1] - x.shape[2],
                    0,
                    sizes[0] - x.shape[1],
                ),
            )
            for x in channels
        ]
    )
    return batch, grids, maximum


class ChannelEncoder(nn.Module):
    """Encode dense batches or lists of channels from different sampling configurations."""

    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Linear(1024, 128)
        self.norm_in = nn.LayerNorm(128)
        self.position = nn.Sequential(nn.Linear(36, 128), nn.GELU(), nn.Linear(128, 128))
        layer = nn.TransformerEncoderLayer(
            128, 4, 256, dropout=0.0, activation=exact_gelu, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(
            layer, 2, norm=nn.LayerNorm(128), enable_nested_tensor=False
        )

    def forward(self, channels, sampling):
        homogeneous = (
            isinstance(channels, torch.Tensor)
            and len(sampling) > 0
            and all(equal_sampling(sampling[0], v) for v in sampling[1:])
        )
        if homogeneous:
            if (
                len(sampling) != len(channels)
                or channels.dtype != torch.float32
                or not torch.isfinite(channels).all()
            ):
                raise ValueError("Finite float32 CSI with own sampling metadata")
            pos = delay_patch_coordinates(sampling[0], channels[0])
            x, energy = delay_fields(channels, sampling[0])
            grid = (
                channels.shape[3],
                (channels.shape[4] + 15) // 16,
                (channels.shape[4] + 15) // 16,
            )
            x = F.pad(
                x, (0, grid[2] * 16 - channels.shape[4], 0, grid[1] * 16 - channels.shape[4])
            )
            e = (
                energy.reshape(len(channels), grid[0], 2)
                .mean(-1)[:, :, None, None, None]
                .expand(-1, -1, grid[1], grid[2], -1)
            )
            code = torch.cat(
                (pos[None].expand(len(channels), -1, -1, -1, -1), e), -1
            ).flatten(1, 3)
            tokens = self.norm_in(self.patch_embed(patch_rows(x))) + self.position(code)
            memory = self.encoder(tokens, src_key_padding_mask=None)
            return (
                memory,
                torch.zeros(memory.shape[:2], device=memory.device, dtype=torch.bool),
                (grid,) * len(channels),
            )
        xs = samples(channels)
        if len(xs) != len(sampling):
            raise ValueError("Own known sampling per observation")
        values = []
        positions = []
        for x, info in zip(xs, sampling):
            pos = delay_patch_coordinates(info, x)
            value, energy = delay_fields(x[None], info)
            grid = pos.shape[:3]
            e = (
                energy.reshape(grid[0], 2)
                .mean(-1)[:, None, None, None]
                .expand(-1, grid[1], grid[2], -1)
            )
            positions.append(torch.cat((pos, e), -1))
            values.append(value[0])
        x, grids, maximum = pad_channels(values, PATCH)
        code = x.new_zeros((len(xs), *maximum, 36))
        valid = torch.zeros((len(xs), *maximum), dtype=torch.bool, device=x.device)
        for row, (grid, pos) in enumerate(zip(grids, positions)):
            d, p, q = grid
            code[row, :d, :p, :q] = pos
            valid[row, :d, :p, :q] = True
        padding = ~valid.flatten(1)
        tokens = self.norm_in(self.patch_embed(patch_rows(x))) + self.position(
            code.flatten(1, 3)
        )
        memory = self.encoder(tokens, src_key_padding_mask=padding if padding.any() else None)
        return memory.masked_fill(padding[..., None], 0.0), padding, grids
