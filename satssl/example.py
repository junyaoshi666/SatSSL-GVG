"""Small synthetic inputs for the examples and tests. No observations from the study."""
from datetime import date, timedelta

import numpy as np
import torch
from torch.nn import functional as F

from .inputs import Event, make_history, stack_histories


def history(seed=0, target=date(2025, 7, 22)):
    rng = np.random.default_rng(seed)
    events = []
    for i, lag in enumerate((71, 64, 60, 51, 48, 39, 30, 26, 17, 14, 10, 2)):
        s1 = i % 2 == 0
        x = rng.uniform(0.01, 0.25 if s1 else 0.6, (2 if s1 else 10, 3, 3)).astype("float32")
        valid = rng.random((3, 3)) > 0.2
        valid[1, 1] = True
        events.append(Event(target - timedelta(days=lag), "S1" if s1 else "S2", x, valid, int(s1)))
    return make_history(events, target)


def training_batch():
    independent = stack_histories([history(i) for i in range(16)])
    center = date(2025, 7, 22)
    paired = stack_histories([history(100 + i, center + timedelta(days=i % 15 - 7)) for i in range(32)])
    generator = torch.Generator().manual_seed(31)
    ground = F.normalize(torch.randn(32, 256, generator=generator), dim=1)
    positions = torch.randperm(32, generator=generator)[:16]
    return independent, paired, positions, ground
