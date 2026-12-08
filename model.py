"""Dual-stream 3D segmentation architecture for paired DCE and DWI volumes."""
from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F


def _norm(channels):
    return nn.InstanceNorm3d(channels, affine=True, eps=1e-5)


def _pad(kernel):
    return tuple(k // 2 for k in kernel) if isinstance(kernel, tuple) else kernel // 2


def _spatial_geometry(spacing):
    spacing = tuple(float(s) for s in spacing)
    if len(spacing) != 3 or min(spacing) <= 0:
        raise ValueError("spacing must contain three positive D, H, W spacings")
    ratio = max(spacing) / min(spacing)
    stride = (2, 2, 2) if ratio <= 1.5 else tuple(1 if s >= 0.9 * max(spacing) else 2 for s in spacing)
    def kernel(base, values):
        return tuple(1 if s >= 2.0 * min(values) else base for s in values)
    return stride, kernel(5, spacing), kernel(3, spacing), kernel(3, tuple(s / st for s, st in zip(spacing, stride)))


class ModalityStem3D(nn.Module):
    """Modality-specific convolutional stem with depthwise spatial mixing."""

    def __init__(self, stride, kernel, conv_kernel):
        super().__init__()
        self.conv = nn.Conv3d(1, 32, conv_kernel, stride=stride, padding=_pad(conv_kernel), bias=False)
        self.norm1 = _norm(32)
        self.dw = nn.Conv3d(32, 32, kernel, padding=_pad(kernel), groups=32, bias=False)
        self.norm2 = _norm(32)
        self.pw = nn.Conv3d(32, 64, 1, bias=False)
        self.norm3 = _norm(64)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.act(self.norm1(self.conv(x)))
        x = self.act(self.norm2(self.dw(x)))
        return self.act(self.norm3(self.pw(x)))


class DWConvBlock3D(nn.Module):
    """Pointwise expansion, depthwise convolution and pointwise projection."""

    def __init__(self, cin, cout, stride=1, kernel=3, expand=1):
        super().__init__()
        hidden = cin * expand
        self.pw1 = nn.Conv3d(cin, hidden, 1, bias=False)
        self.norm1 = _norm(hidden)
        self.dw = nn.Conv3d(hidden, hidden, kernel, stride=stride,
                            padding=_pad(kernel), groups=hidden, bias=False)
        self.norm2 = _norm(hidden)
        self.pw2 = nn.Conv3d(hidden, cout, 1, bias=False)
        self.norm3 = _norm(cout)
        self.act = nn.GELU()
        strides = (stride,) * 3 if isinstance(stride, int) else stride
        self.use_residual = cin == cout and all(s == 1 for s in strides)

    def forward(self, x):
        y = self.act(self.norm1(self.pw1(x)))
        y = self.act(self.norm2(self.dw(y)))
        y = self.norm3(self.pw2(y))
        return self.act(x + y) if self.use_residual else self.act(y)


class DwSepDownsample3D(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.dw = nn.Conv3d(cin, cin, 3, stride=2, padding=1, groups=cin, bias=False)
        self.norm = _norm(cin)
        self.pw = nn.Conv3d(cin, cout, 1, bias=False)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.pw(self.act(self.norm(self.dw(x)))))


class UtilityGateFusion3D(nn.Module):
    """Regional modality utility from detached features and auxiliary predictions."""

    def __init__(self, channels=128):
        super().__init__()
        self.region_pool = (1, 2, 2)
        self.gate_cap = 0.2
        self.register_buffer("gate_strength", torch.tensor(0.0))
        with torch.random.fork_rng(devices=[]):
            self.aux_dce = self._aux_head(channels)
            self.aux_dwi = self._aux_head(channels)
            self.gate_net = nn.Sequential(
                nn.Conv3d(3 * channels + 4, 16, 1, bias=False),
                nn.GroupNorm(4, 16), nn.GELU(),
                nn.Conv3d(16, 16, 3, padding=1, bias=False),
                nn.GroupNorm(4, 16), nn.GELU(),
                nn.Conv3d(16, 1, 1),
            )
        self.aux_dwi.load_state_dict(self.aux_dce.state_dict())
        nn.init.zeros_(self.gate_net[-1].weight)
        nn.init.zeros_(self.gate_net[-1].bias)

    @staticmethod
    def _aux_head(channels):
        return nn.Sequential(
            nn.Conv3d(channels, 16, 1, bias=False),
            nn.GroupNorm(4, 16), nn.GELU(),
            nn.Conv3d(16, 16, 3, padding=1, bias=False),
            nn.GroupNorm(4, 16), nn.GELU(),
            nn.Conv3d(16, 2, 1),
        )

    def set_gate_strength(self, strength):
        self.gate_strength.fill_(float(strength))

    def forward(self, f0, f1, presence):
        p0, p1 = presence[:, 0:1], presence[:, 1:2]
        z0 = F.group_norm(f0.detach().float(), 8) * p0.float()
        z1 = F.group_norm(f1.detach().float(), 8) * p1.float()
        a0, a1 = self.aux_dce(z0), self.aux_dwi(z1)
        p0p, p1p = a0.float().softmax(1), a1.float().softmax(1)
        u = torch.cat((z0, z1, (z0 - z1).abs(), p0p.detach(), p1p.detach()), dim=1)
        spatial = f0.shape[-3:]
        if all(s >= p for s, p in zip(spatial, self.region_pool)):
            u = F.avg_pool3d(u, self.region_pool, stride=self.region_pool)
        s_region = torch.tanh(self.gate_net(u))
        s = F.interpolate(s_region, size=spatial, mode="trilinear", align_corners=False)
        return s, (a0, a1), s_region


class RejectableLocalRead3D(nn.Module):
    """Rank-8 local cross-modal reads with a zero-residual empty candidate."""

    def __init__(self, channels=128, rank=8):
        super().__init__()
        self.query = nn.Conv3d(channels, rank, 1, bias=False)
        self.key = nn.Conv3d(channels, rank, 1, bias=False)
        self.value = nn.Conv3d(channels, rank, 1, bias=False)
        self.output = nn.Conv3d(rank, channels, 1, bias=False)
        self.reject_score = nn.Parameter(torch.tensor(1.0))
        nn.init.zeros_(self.output.weight)

    def forward(self, query_features, candidate_features, paired):
        query = F.normalize(self.query(query_features).float(), dim=1)
        key = F.normalize(self.key(candidate_features).float(), dim=1)
        value = self.value(candidate_features)
        height, width = value.shape[-2:]
        pad = (1, 1, 1, 1, 0, 0)
        keys, values = F.pad(key, pad), F.pad(value, pad)
        valid = F.pad(query.new_ones((1, 1, 1, height, width)), pad)
        numerator = torch.zeros_like(value)
        mass = torch.zeros_like(query[:, :1])
        for y in range(3):
            for x in range(3):
                region = (..., slice(y, y + height), slice(x, x + width))
                similarity = 4 * (query * keys[region]).sum(dim=1, keepdim=True)
                weight = F.relu(similarity - self.reject_score) * valid[region]
                mass = mass + weight
                if (y, x) != (1, 1):
                    numerator = numerator + weight.to(value.dtype) * (values[region] - value)
        residual = self.output(numerator / (1 + mass).to(numerator.dtype))
        return residual * paired.reshape(-1, 1, 1, 1, 1).to(residual.dtype)


class BidirectionalLocalFusion3D(nn.Module):
    """Channel and utility offsets with a bounded, shared bidirectional reader."""

    def __init__(self, channels=128, conditional_offset=False):
        super().__init__()
        self.channels = channels
        self.gate = UtilityGateFusion3D(channels)
        self.channel_raw = nn.Parameter(torch.zeros(1, channels, 1, 1, 1))
        self.register_buffer("channel_cap", torch.tensor(0.125))
        with torch.random.fork_rng(devices=[]):
            self.dwi_local_read = RejectableLocalRead3D(channels)
        self.conditional_head = None
        if conditional_offset:
            self.register_buffer("conditional_cap", torch.tensor(0.05))
            with torch.random.fork_rng(devices=[]):
                self.conditional_head = nn.Sequential(
                    nn.LayerNorm(2 * channels), nn.Linear(2 * channels, 8),
                    nn.GELU(), nn.Linear(8, channels, bias=False),
                )
                nn.init.zeros_(self.conditional_head[-1].weight)

    def forward(self, f0, f1, presence):
        p0, p1 = presence.to(dtype=f0.dtype).split(1, dim=1)
        both = (p0 > 0) & (p1 > 0)
        mean = (p0 * f0 + p1 * f1) / (p0 + p1).clamp_min(1e-6)
        mean = torch.where((p0 + p1) <= 0, 0.5 * (f0 + f1), mean)
        s, aux, s_region = self.gate(f0, f1, presence)
        channel = self.channel_cap.to(f0.dtype) * torch.tanh(self.channel_raw.to(f0.dtype))
        strength = self.gate.gate_strength.to(device=s.device, dtype=s.dtype)
        spatial = strength * self.gate.gate_cap * s.to(f0.dtype)
        delta = f1 - f0
        fused = mean + 2.0 * channel * (f1 - mean)
        correction = spatial * delta
        fused = fused + torch.where(both, correction, torch.zeros_like(correction))
        if self.conditional_head is not None:
            stats = torch.cat((mean.mean((2, 3, 4)), delta.abs().mean((2, 3, 4))), dim=1)
            raw = torch.tanh(self.conditional_head(stats))
            offset = 0.5 * self.conditional_cap * (raw - raw.mean(dim=1, keepdim=True))
            correction = offset.reshape(-1, self.channels, 1, 1, 1).to(f0.dtype) * delta
            fused = fused + torch.where(both, correction, torch.zeros_like(correction))
        fused = torch.where((p0 > 0) & (p1 <= 0), f0,
                            torch.where((p1 > 0) & (p0 <= 0), f1, fused))
        read = self.dwi_local_read(f0, f1, both.flatten())
        reverse = self.dwi_local_read(f1, f0, both.flatten())
        local_delta = 0.25 * torch.tanh(0.5 * (read + reverse)).to(fused.dtype)
        return fused + local_delta, {"modality_logits": aux, "utility_region": s_region}


def _chunked_wkv(key, value, log_decay, bonus, chunk):
    """Numerically scaled weighted key-value recurrence along the last axis."""
    key, value, log_decay, bonus = key.float(), value.float(), log_decay.float(), bonus.float()
    lines, channels, steps = key.shape
    key = key.clamp(-20.0, 20.0)
    key = key - key.amax(dim=-1, keepdim=True)
    out = key.new_empty(lines, channels, steps)
    carry_num = key.new_zeros(lines, channels)
    carry_den = key.new_zeros(lines, channels)
    ld = log_decay.view(1, channels, 1)
    bn = bonus.view(1, channels, 1)
    for start in range(0, steps, chunk):
        end = min(start + chunk, steps)
        kc, vc = key[..., start:end], value[..., start:end]
        width = kc.shape[-1]
        idx = torch.arange(width, device=key.device, dtype=key.dtype).view(1, 1, width)
        c = kc.exp()
        scale = (-idx * ld).exp()
        cs_v = torch.cumsum(c * vc * scale, dim=-1)
        cs_d = torch.cumsum(c * scale, dim=-1)
        excl_v = torch.cat((torch.zeros_like(cs_v[..., :1]), cs_v[..., :-1]), dim=-1)
        excl_d = torch.cat((torch.zeros_like(cs_d[..., :1]), cs_d[..., :-1]), dim=-1)
        dec = (idx * ld).exp()
        carry_decay = ((idx + 1) * ld).exp()
        b = (bn + kc).exp()
        num = carry_num.unsqueeze(-1) * carry_decay + dec * excl_v + b * vc
        den = carry_den.unsqueeze(-1) * carry_decay + dec * excl_d + b
        out[..., start:end] = num / (den + 1e-6)
        chunk_decay = (width * log_decay.view(1, channels)).exp()
        carry_num = carry_num * chunk_decay + (dec * cs_v)[..., -1]
        carry_den = carry_den * chunk_decay + (dec * cs_d)[..., -1]
    return out


class TriAxisWKV3D(nn.Module):
    """Bidirectional WKV along depth, height and width."""

    def __init__(self, channels, chunk=32):
        super().__init__()
        self.chunk = chunk
        self.key = nn.Conv3d(channels, channels, 1, bias=False)
        self.value = nn.Conv3d(channels, channels, 1, bias=False)
        self.receptance = nn.Conv3d(channels, channels, 1, bias=False)
        self.log_decay = nn.Parameter(torch.full((6, channels), -0.6931))
        self.bonus = nn.Parameter(torch.zeros(6, channels))
        self.mix = nn.Conv3d(channels, channels, 1, bias=False)

    def _axis(self, key, value, dim, log_decay, bonus):
        batch, channels = key.shape[:2]
        other = [size for i, size in enumerate(key.shape) if i not in (0, 1, dim)]
        planes = math.prod(other)
        steps = key.shape[dim]
        def flatten(x):
            return x.movedim(dim, -1).reshape(batch, channels, planes, steps).permute(2, 0, 1, 3).reshape(planes * batch, channels, steps)
        out = _chunked_wkv(flatten(key), flatten(value), log_decay, bonus, self.chunk)
        return out.reshape(planes, batch, channels, steps).permute(1, 2, 0, 3).contiguous().reshape(batch, channels, *other, steps).movedim(-1, dim)

    def forward(self, x):
        key, value = self.key(x), self.value(x)
        directions = []
        for axis in (2, 3, 4):
            for reverse in (False, True):
                direction = (axis - 2) * 2 + int(reverse)
                decay = self.log_decay[direction].clamp(-2.0, -1e-4)
                bonus = self.bonus[direction].clamp(-10.0, 10.0)
                k = key.flip(axis) if reverse else key
                v = value.flip(axis) if reverse else value
                out = self._axis(k, v, axis, decay, bonus)
                directions.append(out.flip(axis) if reverse else out)
        aggregate = sum(directions) / 6
        return self.mix(aggregate) * torch.sigmoid(self.receptance(x))


class RWKVOperator3D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = _norm(channels)
        self.wkv = TriAxisWKV3D(channels)

    def forward(self, x):
        return x + self.wkv(self.norm(x))


class LocalContextExpertBlock3D(nn.Module):
    """A dynamic spatial mixture of a local block and RWKV context."""

    def __init__(self, channels):
        super().__init__()
        self.local = DWConvBlock3D(channels, channels, expand=6)
        self.context = RWKVOperator3D(channels)
        with torch.random.fork_rng(devices=[]):
            self.router_norm = _norm(channels)
            self.router = nn.Sequential(
                nn.Conv3d(channels, max(16, channels // 8), 1), nn.GELU(),
                nn.Conv3d(max(16, channels // 8), 2, 1),
            )
            nn.init.zeros_(self.router[-1].weight)
            nn.init.zeros_(self.router[-1].bias)
            with torch.no_grad():
                self.router[-1].bias[1] = math.log(0.12 / 0.88)

    def forward(self, x):
        local, context = self.local(x), self.context(x)
        weights = torch.softmax(self.router(self.router_norm(x)), dim=1)
        return weights[:, :1] * local + weights[:, 1:2] * context


class _SpatialBlock(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x)


class SkipConcatFusion3D(nn.Module):
    def __init__(self, dec_ch, skip_ch, out_ch):
        super().__init__()
        self.reduce = nn.Conv3d(dec_ch + skip_ch, out_ch, 1, bias=False)
        self.norm = _norm(out_ch)
        self.act = nn.GELU()

    def forward(self, dec, skip):
        if dec.shape[-3:] != skip.shape[-3:]:
            dec = F.interpolate(dec, size=skip.shape[-3:], mode="trilinear", align_corners=False)
        return self.act(self.norm(self.reduce(torch.cat((dec, skip), dim=1))))


class DMFDecoder(nn.Module):
    def __init__(self, stride, deep_supervision):
        super().__init__()
        self.deep_supervision = deep_supervision
        self.stride = stride
        self.fuse3 = SkipConcatFusion3D(512, 384, 384)
        self.refine3 = nn.Sequential(*[DWConvBlock3D(384, 384) for _ in range(2)])
        self.fuse2 = SkipConcatFusion3D(384, 256, 256)
        self.refine2 = nn.Sequential(*[DWConvBlock3D(256, 256) for _ in range(2)])
        self.fuse1 = SkipConcatFusion3D(256, 128, 128)
        self.refine1 = nn.Sequential(*[DWConvBlock3D(128, 128) for _ in range(2)])
        self.head4 = nn.Conv3d(512, 2, 1)
        self.head3 = nn.Conv3d(384, 2, 1)
        self.head2 = nn.Conv3d(256, 2, 1)
        self.head1 = nn.Conv3d(128, 2, 1)
        self.up_half = DWConvBlock3D(128, 64)
        self.up_full = DWConvBlock3D(64, 32)
        self.skip_half_proj = nn.Conv3d(64, 64, 1, bias=False)
        self.skip_full_proj = nn.Conv3d(32, 32, 1, bias=False)
        nn.init.zeros_(self.skip_half_proj.weight)
        nn.init.zeros_(self.skip_full_proj.weight)
        self.head0 = nn.Conv3d(32, 2, 1)

    def forward(self, features, target_size, high_resolution):
        s1, s2, s3, s4 = features
        half, full = high_resolution
        d = s4
        out4 = self.head4(d)
        d = self.refine3(self.fuse3(d, s3))
        out3 = self.head3(d)
        d = self.refine2(self.fuse2(d, s2))
        out2 = self.head2(d)
        d = self.refine1(self.fuse1(d, s1))
        out1 = self.head1(d)
        d = self.up_half(F.interpolate(d, scale_factor=self.stride, mode="trilinear", align_corners=False))
        skip = self.skip_half_proj(half)
        if skip.shape[-3:] != d.shape[-3:]:
            skip = F.interpolate(skip, size=d.shape[-3:], mode="trilinear", align_corners=False)
        d = d + skip
        d = self.up_full(F.interpolate(d, scale_factor=self.stride, mode="trilinear", align_corners=False))
        skip = self.skip_full_proj(full)
        if skip.shape[-3:] != d.shape[-3:]:
            skip = F.interpolate(skip, size=d.shape[-3:], mode="trilinear", align_corners=False)
        out0 = self.head0(d + skip)
        if out0.shape[-3:] != target_size:
            out0 = F.interpolate(out0, size=target_size, mode="trilinear", align_corners=False)
        return [out0, out1, out2, out3, out4] if self.deep_supervision else out0


class DMFNet(nn.Module):
    """Paired DCE/DWI MRI lesion segmentation with bidirectional fusion and RWKV."""

    def __init__(self, spacing=(4.0, 1.5, 1.5), deep_supervision=False, conditional_offset=False):
        super().__init__()
        stride, stem_kernel, conv_kernel, enc_kernel = _spatial_geometry(spacing)
        self.stems = nn.ModuleList(ModalityStem3D(stride, stem_kernel, conv_kernel) for _ in range(2))
        self.enc0 = nn.ModuleList(
            DWConvBlock3D(64, 128, stride=stride, kernel=enc_kernel, expand=6) for _ in range(2)
        )
        self.full_stem = nn.Sequential(
            nn.Conv3d(2, 32, (1, 3, 3), padding=(0, 1, 1), bias=False),
            _norm(32), nn.GELU(),
        )
        self.fusion = BidirectionalLocalFusion3D(128, conditional_offset)
        self.s1 = nn.Sequential(*[DWConvBlock3D(128, 128, expand=6) for _ in range(3)])
        self.down2 = DwSepDownsample3D(128, 256)
        self.down3 = DwSepDownsample3D(256, 384)
        self.down4 = DwSepDownsample3D(384, 512)
        self.s2 = nn.Sequential(_SpatialBlock(LocalContextExpertBlock3D(256)),
                                *[DWConvBlock3D(256, 256, expand=6) for _ in range(2)])
        self.ctx3 = _SpatialBlock(DWConvBlock3D(384, 384, expand=6))
        self.ctx4 = _SpatialBlock(DWConvBlock3D(512, 512, expand=6))
        self._localctx_block = self.s2[0].net
        self.decoder = DMFDecoder(stride, deep_supervision)

    def forward(self, x, return_auxiliary=False):
        if x.ndim != 5 or x.shape[1] != 2:
            raise ValueError("Expected [B, 2, D, H, W] with DCE followed by DWI.")
        presence = (x.abs().flatten(2).amax(dim=2) > 0).reshape(x.shape[0], 2, 1, 1, 1)
        half = [stem(x[:, i:i+1]) for i, stem in enumerate(self.stems)]
        f0, f1 = [enc(t) for enc, t in zip(self.enc0, half)]
        fused, aux = self.fusion(f0, f1, presence)
        e1 = self.s1(fused)
        e2 = self.s2(self.down2(e1))
        e3 = self.ctx3(self.down3(e2))
        e4 = self.ctx4(self.down4(e3))
        p = presence.unsqueeze(2).to(x.dtype)
        skip_half = (torch.stack(half, dim=1) * p).sum(1) / (p.sum(1) + 1e-6)
        skip_full = self.full_stem(x)
        out = self.decoder((e1, e2, e3, e4), x.shape[-3:], (skip_half, skip_full))
        return (out, aux) if return_auxiliary else out
