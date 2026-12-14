"""Masked event prediction, EMA targets and the SatSSL objective."""
from __future__ import annotations

import copy
import math

import torch
from torch import nn
import torch.nn.functional as F

from .encoder import SharedEncoder


class CrossAttentionBlock(nn.Module):
    def __init__(self, d_model: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(d_model)
        self.memory_norm = nn.LayerNorm(d_model)
        self.attention = nn.MultiheadAttention(d_model, 8, dropout=dropout, batch_first=True)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 512), nn.GELU(), nn.Dropout(dropout), nn.Linear(512, d_model)
        )

    def forward(self, query: torch.Tensor, memory: torch.Tensor, memory_padding: torch.Tensor) -> torch.Tensor:
        update, _ = self.attention(
            self.query_norm(query), self.memory_norm(memory), self.memory_norm(memory),
            key_padding_mask=memory_padding, need_weights=False,
        )
        query = query + update
        return query + self.ffn(self.ffn_norm(query))


class MaskedEventPredictor(nn.Module):
    def __init__(self, d_model: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.time = nn.Sequential(nn.Linear(2, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.modality = nn.Embedding(3, d_model, padding_idx=0)
        self.orbit = nn.Embedding(4, d_model, padding_idx=0)
        self.identity = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.blocks = nn.ModuleList([CrossAttentionBlock(d_model, dropout) for _ in range(2)])
        self.output = nn.LayerNorm(d_model)

    def target_queries(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        relative = (-batch["relative_days"].float()).clamp_min(0.0) / 184.0
        time = torch.stack([batch["absolute_days"].float(), relative], dim=-1)
        orbit = batch.get("orbit", torch.zeros_like(batch["modality"]))
        return self.identity + self.time(time) + self.modality(batch["modality"].long()) + self.orbit(orbit.long())

    def forward(self, batch: dict[str, torch.Tensor], memory: torch.Tensor, memory_present: torch.Tensor) -> torch.Tensor:
        query = self.target_queries(batch)
        for block in self.blocks:
            query = block(query, memory, ~memory_present.bool())
        return self.output(query)


class EMATeacher(nn.Module):
    EXCLUDED_PREFIXES = ("queries", "query_attention", "query_norm")

    def __init__(self, student: SharedEncoder) -> None:
        super().__init__()
        self.encoder = copy.deepcopy(student).eval()
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, student: SharedEncoder, momentum: float) -> None:
        teacher_parameters = dict(self.encoder.named_parameters())
        for name, student_parameter in student.named_parameters():
            if name.startswith(self.EXCLUDED_PREFIXES):
                continue
            teacher_parameter = teacher_parameters[name]
            teacher_parameter.mul_(momentum).add_(student_parameter.detach(), alpha=1.0 - momentum)


def ema_momentum(step: int, total_steps: int, start: float = 0.996, end: float = 0.9999) -> float:
    progress = min(max(step / max(total_steps - 1, 1), 0.0), 1.0)
    return end - (end - start) * (math.cos(math.pi * progress) + 1.0) / 2.0


def satellite_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    artificial_target: torch.Tensor,
    valid_fraction: torch.Tensor,
) -> torch.Tensor:
    if torch.any(artificial_target & ~torch.isfinite(target).all(dim=-1)):
        raise AssertionError("Non-finite natural target")
    squared = (F.layer_norm(prediction, (prediction.shape[-1],)) - F.layer_norm(target.detach(), (target.shape[-1],))).square().mean(dim=-1)
    sample_losses = []
    for index in range(len(prediction)):
        mask = artificial_target[index]
        if not mask.any():
            raise AssertionError("Sample has no artificial target")
        weights = valid_fraction[index, mask]
        sample_losses.append((squared[index, mask] * weights).sum() / weights.sum().clamp_min(1e-6))
    return torch.stack(sample_losses).mean()


def make_student_view(batch: dict[str, torch.Tensor], masks: dict[str, object]) -> dict[str, torch.Tensor]:
    view = {key: value.clone() for key, value in batch.items()}
    device = batch["values"].device
    spatial_keep = masks["spatial_keep_mask"].to(device)
    view["valid_mask"] = view["valid_mask"] * spatial_keep
    view["values"] = view["values"] * spatial_keep[:, :, None]
    view["event_present"] = masks["student_event_present"].to(device)
    hidden = ~view["event_present"].bool()
    view["modality"][hidden] = 0
    if "orbit" in view:
        view["orbit"][hidden] = 0
    return view
