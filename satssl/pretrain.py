"""SatSSL and SatSSL+GVG pretraining on caller-supplied, aligned batches."""
import math
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from .encoder import SharedEncoder
from .guidance import ground_loss
from .inputs import validate_batch
from .masking import StructuredMaskSampler
from .pretext import EMATeacher, MaskedEventPredictor, ema_momentum, make_student_view, satellite_loss

STEPS = 18492
GUIDANCE_MAX = 0.33419320136226477


def select_pairs(dates, areas, rng):
    """Draw rows and SSL positions from a screened catalog of eligible area–date records."""
    days = np.asarray(dates, dtype="datetime64[D]")
    areas = np.asarray(areas)
    if days.ndim != 1 or areas.shape != days.shape or len(days) < 32 or np.isnat(days).any():
        raise ValueError("Provide at least 32 paired dates and corresponding area codes.")
    years = days.astype("datetime64[Y]")
    ordered = np.argsort(days, kind="stable")
    for _ in range(100):
        anchor = int(rng.integers(len(days)))
        same = (years == years[anchor]) & (abs(days - days[anchor]) <= np.timedelta64(7, "D"))
        rows, used = [anchor], {areas[anchor]}
        for i in rng.permutation(ordered[same[ordered]]):
            if areas[i] in used:
                continue
            rows.append(int(i))
            used.add(areas[i])
            if len(rows) == 32:
                return np.asarray(rows), np.sort(rng.choice(32, 16, replace=False))
    raise ValueError("Could not draw 32 distinct areas in a same-year ±7 day window.")


def lr_at(step, total_steps):
    warmup = math.ceil(total_steps * 0.05)
    if step < warmup:
        return 1e-4 * (step + 1) / warmup
    progress = (step - warmup) / max(total_steps - warmup - 1, 1)
    return 1e-6 + 0.5 * (1e-4 - 1e-6) * (1 + math.cos(math.pi * progress))


def check_training_batch(batch, paired=False):
    batch = validate_batch(batch)
    # Orbit was absent from the original unlabeled stream and defaults to zero.
    batch.pop("orbit")
    for row, present in enumerate(batch["event_present"]):
        if present.sum() < 5 or batch["relative_days"][row, present].unique().numel() < 2:
            raise ValueError("Training histories need at least five events on at least two dates.")
        if paired and batch["modality"][row, present].unique().numel() != 2:
            raise ValueError("Paired histories require both sensors.")
    return batch


class Trainer:
    """One update consumes 16 independent histories and 32 paired histories."""
    def __init__(self, variant="satssl_gvg", seed=42, device="cpu",
                 total_steps=STEPS, guidance_max=GUIDANCE_MAX, bf16=None):
        if variant not in ("satssl", "satssl_gvg") or total_steps < 1:
            raise ValueError("Invalid variant or total_steps.")
        self.variant, self.seed = variant, seed
        self.device = torch.device(device)
        self.bf16 = self.device.type == "cuda" if bf16 is None else bf16
        self.total_steps, self.maximum, self.index = total_steps, guidance_max, 0
        torch.manual_seed(seed)
        self.student = SharedEncoder().to(self.device).train()
        self.predictor = MaskedEventPredictor().to(self.device).train()
        self.teacher = EMATeacher(self.student).to(self.device)
        self.params = list(self.student.parameters()) + list(self.predictor.parameters())
        self.optimizer = torch.optim.AdamW(self.params, lr=1e-4, weight_decay=0.05)

    def _amp(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16)

    def _self_loss(self, batch, key):
        masks = StructuredMaskSampler().sample({k: v.cpu() for k, v in batch.items()}, seed=key)
        view = make_student_view(batch, masks)
        with torch.no_grad():
            target = self.teacher.encoder(batch)["event_states"]
        with self._amp():
            states = self.student(view)["event_states"]
            pred = self.predictor(batch, states, view["event_present"])
            fraction = batch["valid_mask"].float().mean((-1, -2))
            return satellite_loss(pred.float(), target.float(),
                                  masks["artificial_target"].to(self.device), fraction)

    def step(self, independent, paired, positions, ground=None):
        """Pass 16 distinct positions in the 32-row batch. Ground vectors must follow its row order."""
        s = self.index
        if s >= self.total_steps:
            raise ValueError("Training schedule complete.")
        independent = check_training_batch(independent)
        paired = check_training_batch(paired, paired=True)
        if len(independent["values"]) != 16 or len(paired["values"]) != 32:
            raise ValueError("Use 16 independent and 32 paired histories.")
        positions = torch.as_tensor(positions, device=self.device)
        if (positions.shape != (16,) or positions.dtype not in (torch.uint8, torch.int16, torch.int32, torch.int64)
                or len(positions.unique()) != 16 or positions.min() < 0 or positions.max() >= 32):
            raise ValueError("Expected 16 distinct integer positions from 0 to 31.")
        positions = positions.long()
        if self.variant == "satssl_gvg":
            if ground is None:
                raise ValueError("SatSSL+GVG requires a ground vector per paired record.")
            ground = torch.as_tensor(ground, device=self.device).detach().float()
            if (ground.shape != (32, 256) or not torch.isfinite(ground).all()
                    or (ground.norm(dim=-1) < 1e-12).any()):
                raise ValueError("Expected 32 finite, nonzero 256-D ground vectors.")
        independent = {k: v.to(self.device) for k, v in independent.items()}
        paired = {k: v.to(self.device) for k, v in paired.items()}
        ls = self._self_loss(independent, self.seed * 1_000_000 + s)
        lp = self._self_loss({k: v[positions] for k, v in paired.items()}, (self.seed + 1) * 1_000_000 + s)
        # Both variants execute the clean pass to keep dropout RNG consumption matched.
        with self._amp():
            clean = self.student(paired)["shared_state"]
        g = ground_loss(ground, clean.float()) if self.variant == "satssl_gvg" else clean.float().sum() * 0
        weight = self.maximum * min((s + 1) / math.ceil(self.total_steps * 0.1), 1)
        total = 0.5 * (ls + lp) + weight * g
        if not torch.isfinite(total):
            raise FloatingPointError("Non-finite pretraining objective.")
        self.optimizer.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(self.params, 1.0, error_if_nonfinite=True)
        lr = lr_at(s, self.total_steps)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.optimizer.step()
        self.teacher.update(self.student, ema_momentum(s, self.total_steps))
        self.index += 1
        return dict(step=self.index, loss=total.detach().item(), independent=ls.detach().item(),
                    paired=lp.detach().item(), guidance=g.detach().item(), weight=weight, lr=lr)

    def save_encoder(self, path):
        """Export only student tensors to a new SafeTensors file."""
        path = Path(path)
        if path.exists() or path.suffix != ".safetensors":
            raise ValueError("Use a new .safetensors file.")
        save_file({k: v.detach().cpu().contiguous() for k, v in self.student.state_dict().items()}, str(path))
