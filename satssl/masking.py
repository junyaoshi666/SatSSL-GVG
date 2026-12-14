"""Structured temporal, modality and spatial masks for SatSSL."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch


FAMILIES = ("temporal", "modality", "spatial")


@dataclass(frozen=True)
class MaskConfig:
    family_probabilities: tuple[float, float, float] = (0.60, 0.20, 0.20)
    contiguous_probability: float = 0.70
    target_fraction_min: float = 0.15
    target_fraction_max: float = 0.25
    retained_fraction_min: float = 0.60
    calendar_spans_days: tuple[int, ...] = (5, 8, 11, 16, 24, 35)


class StructuredMaskSampler:
    def __init__(self, config: MaskConfig = MaskConfig()) -> None:
        self.config = config

    @staticmethod
    def _rand(generator: torch.Generator) -> float:
        return float(torch.rand((), generator=generator))

    @staticmethod
    def _choice(values: torch.Tensor, generator: torch.Generator) -> int:
        return int(values[int(torch.randint(len(values), (), generator=generator))])

    def _valid_after(self, present: torch.Tensor, dates: torch.Tensor, target: torch.Tensor) -> bool:
        visible = present & ~target
        original = int(present.sum())
        return (
            int(visible.sum()) >= 4
            and int(torch.unique(dates[visible]).numel()) >= 2
            and float(visible.sum()) / original >= self.config.retained_fraction_min
        )

    def _temporal(self, present: torch.Tensor, dates: torch.Tensor, generator: torch.Generator) -> tuple[torch.Tensor, str]:
        indices = torch.nonzero(present, as_tuple=False).flatten()
        n = len(indices)
        low = max(1, int(math.ceil(n * self.config.target_fraction_min)))
        high = max(low, int(math.floor(n * self.config.target_fraction_max)))
        high = min(high, n - 4, int(n * (1.0 - self.config.retained_fraction_min)))
        if high < 1:
            raise AssertionError("Sequence too short for temporal masking")
        k = int(torch.randint(low, high + 1, (), generator=generator))
        contiguous = self._rand(generator) < self.config.contiguous_probability
        for _ in range(32):
            if contiguous:
                center = self._choice(indices, generator)
                span = self.config.calendar_spans_days[int(torch.randint(len(self.config.calendar_spans_days), (), generator=generator))]
                ordered = indices[torch.argsort(torch.abs(dates[indices] - dates[center]))]
                within = ordered[torch.abs(dates[ordered] - dates[center]) <= span]
                chosen = within[:k] if len(within) >= k else ordered[:k]
                subtype = "contiguous"
            else:
                chosen = indices[torch.randperm(n, generator=generator)[:k]]
                subtype = "scattered"
            target = torch.zeros_like(present)
            target[chosen] = True
            if self._valid_after(present, dates, target):
                return target, subtype
        raise AssertionError("Unable to draw a guarded temporal mask")

    def _modality(self, present: torch.Tensor, dates: torch.Tensor, modality: torch.Tensor, generator: torch.Generator) -> torch.Tensor | None:
        eligible = []
        total = int(present.sum())
        if total < 8:
            return None
        minimum_hidden = max(2, int(math.ceil(total * self.config.target_fraction_min)))
        for code in (1, 2):
            own = present & modality.eq(code)
            other = present & modality.ne(code)
            if int(own.sum()) >= minimum_hidden and int(other.sum()) >= 2:
                eligible.append(code)
        if not eligible:
            return None
        for _ in range(32):
            code = eligible[int(torch.randint(len(eligible), (), generator=generator))]
            own_indices = torch.nonzero(present & modality.eq(code), as_tuple=False).flatten()
            center = self._choice(own_indices, generator)
            span = self.config.calendar_spans_days[int(torch.randint(len(self.config.calendar_spans_days), (), generator=generator))]
            chosen = own_indices[torch.abs(dates[own_indices] - dates[center]) <= span]
            if len(chosen) < minimum_hidden:
                continue
            max_hidden = min(
                len(chosen),
                int(present.sum()) - 4,
                int(math.floor(int(present.sum()) * self.config.target_fraction_max)),
            )
            chosen = chosen[:max_hidden]
            target = torch.zeros_like(present)
            target[chosen] = True
            if int(target.sum()) >= minimum_hidden and self._valid_after(present, dates, target):
                return target
        return None

    def sample(self, batch: dict[str, torch.Tensor], seed: int) -> dict[str, object]:
        present = batch["event_present"].bool().cpu()
        dates = batch["relative_days"].long().cpu()
        modality = batch["modality"].long().cpu()
        valid_cells = batch.get("valid_mask")
        valid_cells = valid_cells.bool().cpu() if valid_cells is not None else torch.ones((present.shape[0], present.shape[1], 3, 3), dtype=torch.bool)
        b, n = present.shape
        generator = torch.Generator().manual_seed(seed)
        artificial = torch.zeros_like(present)
        student_present = present.clone()
        spatial_keep = torch.ones((b, n, 3, 3), dtype=torch.bool)
        families: list[str] = []
        subtypes: list[str] = []
        fallback_count = 0
        spatial_records: list[dict[str, object] | None] = []
        for i in range(b):
            draw = self._rand(generator)
            family = "temporal" if draw < 0.60 else ("modality" if draw < 0.80 else "spatial")
            if family == "temporal":
                target, subtype = self._temporal(present[i], dates[i], generator)
                artificial[i] = target
                student_present[i] &= ~target
                spatial_records.append(None)
            elif family == "modality":
                target = self._modality(present[i], dates[i], modality[i], generator)
                if target is None:
                    family = "temporal"
                    target, subtype = self._temporal(present[i], dates[i], generator)
                    fallback_count += 1
                else:
                    subtype = "modality_span"
                artificial[i] = target
                student_present[i] &= ~target
                spatial_records.append(None)
            else:
                candidates = []
                for horizontal in (True, False):
                    for row in range(3 if horizontal else 2):
                        for col in range(2 if horizontal else 3):
                            keep = torch.ones((3, 3), dtype=torch.bool)
                            if horizontal:
                                keep[row, col : col + 2] = False
                                cells = [(row, col), (row, col + 1)]
                            else:
                                keep[row : row + 2, col] = False
                                cells = [(row, col), (row + 1, col)]
                            retained = (valid_cells[i, present[i]] & keep).sum(dim=(1, 2))
                            if torch.all(retained > 0):
                                candidates.append((horizontal, row, col, cells, keep))
                if not candidates:
                    family = "temporal"
                    target, subtype = self._temporal(present[i], dates[i], generator)
                    artificial[i] = target
                    student_present[i] &= ~target
                    fallback_count += 1
                    families.append(family)
                    subtypes.append(subtype)
                    spatial_records.append(None)
                    continue
                horizontal, row, col, cells, keep = candidates[int(torch.randint(len(candidates), (), generator=generator))]
                spatial_keep[i, present[i]] = keep
                artificial[i] = present[i]
                subtype = "horizontal" if horizontal else "vertical"
                spatial_records.append(
                    {
                        "orientation": subtype,
                        "cells": cells,
                        "center_involved": (1, 1) in cells,
                    }
                )
            families.append(family)
            subtypes.append(subtype)
        return {
            "natural_valid": present,
            "artificial_target": artificial,
            "student_event_present": student_present,
            "spatial_keep_mask": spatial_keep,
            "family": families,
            "subtype": subtypes,
            "fallback_count": fallback_count,
            "spatial_records": spatial_records,
        }
