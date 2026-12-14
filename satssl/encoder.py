"""Hierarchical encoder for irregular Sentinel-1 and Sentinel-2 acquisitions."""
from __future__ import annotations

import torch
from torch import nn


class PixelStem(nn.Module):
    def __init__(self, input_dim: int, d_model: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.GELU(),
            nn.Linear(128, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.net(values)


class EventSpatialEncoder(nn.Module):
    def __init__(self, d_model: int = 256, heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        self.event_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.position = nn.Parameter(torch.randn(1, 9, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model,
            heads,
            dim_feedforward=512,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)

    def forward(self, pixels: torch.Tensor, valid_cells: torch.Tensor) -> torch.Tensor:
        if pixels.ndim != 3 or pixels.shape[1] != 9:
            raise ValueError(f"Expected [events,9,d], got {pixels.shape}")
        if torch.any(valid_cells.sum(dim=1) == 0):
            raise AssertionError("Zero-valid-cell event entered the spatial encoder")
        pixels = pixels + self.position
        event = self.event_token.expand(len(pixels), -1, -1)
        tokens = torch.cat([event, pixels], dim=1)
        padding = torch.cat(
            [torch.zeros((len(pixels), 1), dtype=torch.bool, device=pixels.device), ~valid_cells], dim=1
        )
        return self.encoder(tokens, src_key_padding_mask=padding)[:, 0]


class SharedEncoder(nn.Module):
    def __init__(self, d_model: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.s2_stem = PixelStem(10, d_model)
        self.s1_stem = PixelStem(2, d_model)
        self.spatial = EventSpatialEncoder(d_model, heads=8, dropout=dropout)
        self.time_embedding = nn.Sequential(
            nn.Linear(2, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )
        self.modality_embedding = nn.Embedding(3, d_model, padding_idx=0)
        self.orbit_embedding = nn.Embedding(4, d_model, padding_idx=0)
        self.quality_embedding = nn.Sequential(
            nn.Linear(2, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )
        layer = nn.TransformerEncoderLayer(
            d_model,
            8,
            dim_feedforward=1024,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal = nn.TransformerEncoder(
            layer, num_layers=4, norm=nn.LayerNorm(d_model), enable_nested_tensor=False
        )

    def encode_events(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        values = batch["values"]
        valid = batch["valid_mask"].bool()
        present = batch["event_present"].bool()
        modality = batch["modality"].long()
        if values.shape[-3:] != (10, 3, 3) or valid.shape[-2:] != (3, 3):
            raise ValueError("The main model accepts centre 3x3 inputs only")
        if torch.any((modality == 0) & present) or torch.any((modality > 0) & ~present):
            raise AssertionError("Modality/padding inconsistency")
        b, n = present.shape
        flat_present = present.reshape(-1)
        flat_values = values.reshape(b * n, 10, 3, 3)[flat_present]
        flat_valid = valid.reshape(b * n, 3, 3)[flat_present]
        flat_modality = modality.reshape(-1)[flat_present]
        if torch.any(flat_valid.sum(dim=(1, 2)) == 0):
            raise AssertionError("Natural zero-valid event entered the sequence")
        flat_values = flat_values * flat_valid[:, None]
        pixels = torch.zeros(
            (len(flat_values), 9, self.d_model), dtype=flat_values.dtype, device=flat_values.device
        )
        s1 = flat_modality == 1
        s2 = flat_modality == 2
        if s1.any():
            pixels[s1] = self.s1_stem(flat_values[s1, :2].permute(0, 2, 3, 1).reshape(-1, 9, 2))
        if s2.any():
            pixels[s2] = self.s2_stem(flat_values[s2].permute(0, 2, 3, 1).reshape(-1, 9, 10))
        encoded = self.spatial(pixels, flat_valid.reshape(-1, 9))
        output = torch.zeros((b * n, self.d_model), dtype=encoded.dtype, device=encoded.device)
        output[flat_present] = encoded
        return output.reshape(b, n, self.d_model)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        present = batch["event_present"].bool()
        if torch.any(present.sum(dim=1) < 1):
            raise AssertionError("Empty event sequence")
        if torch.any(batch["relative_days"][present] > 0):
            raise AssertionError("Future Satellite event")
        events = self.encode_events(batch)
        valid_fraction = batch["valid_mask"].float().mean(dim=(-1, -2))
        quality = batch.get("quality", valid_fraction).float()
        relative = (-batch["relative_days"].float()).clamp_min(0.0) / 184.0
        time = torch.stack([batch["absolute_days"].float(), relative], dim=-1)
        events = (
            events
            + self.time_embedding(time)
            + self.modality_embedding(batch["modality"].long())
            + self.orbit_embedding(batch.get("orbit", torch.zeros_like(batch["modality"])).long())
            + self.quality_embedding(torch.stack([quality, valid_fraction], dim=-1))
        )
        memory = self.temporal(events, src_key_padding_mask=~present)
        z = (memory * present.unsqueeze(-1)).sum(dim=1) / present.sum(dim=1, keepdim=True)
        return {"event_states": memory, "shared_state": z, "event_present": present}
