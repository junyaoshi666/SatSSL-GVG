"""Build causal acquisition histories or read model-ready NumPy archives."""
from dataclasses import dataclass
from datetime import date

import numpy as np
import torch


@dataclass(frozen=True)
class Event:
    day: date
    sensor: str
    pixels: np.ndarray       # [2,3,3] VV,VH or [10,3,3] reflectance
    valid: np.ndarray        # [3,3] common binary pixel mask
    orbit: int = 0           # S1 only. 0 omitted, 1 ascending, 2 descending, 3 other


DTYPES = {"values": torch.float32, "valid_mask": torch.bool, "event_present": torch.bool,
          "modality": torch.int64, "relative_days": torch.int64,
          "absolute_days": torch.float32, "orbit": torch.int64}


def validate_batch(batch):
    """Validate unmasked satellite inputs. Return CPU/device tensors with canonical dtypes."""
    missing = DTYPES.keys() - batch.keys() - {"orbit"}
    if missing:
        raise ValueError(f"Missing arrays: {sorted(missing)}")
    data = {k: torch.as_tensor(batch[k]) for k in DTYPES if k in batch}
    data.setdefault("orbit", torch.zeros_like(data["modality"]))
    shape = data["event_present"].shape
    if len(shape) != 2 or shape[0] < 1 or not 1 <= shape[1] <= 56:
        raise ValueError("Expected a nonempty batch with 1 to 56 event slots.")
    for k, t in data.items():
        tail = {"values": (10, 3, 3), "valid_mask": (3, 3)}.get(k, ())
        if tuple(t.shape) != tuple(shape) + tail:
            raise ValueError(f"Invalid shape for {k}: {t.shape}")
        if t.is_complex() or not torch.isfinite(t).all():
            raise ValueError(f"{k} must be real and finite. Zero-fill invalid pixels.")
        if DTYPES[k] == torch.bool and ((t != 0) & (t != 1)).any():
            raise ValueError(f"Expected 0/1 in {k}")
        if DTYPES[k] == torch.int64 and t.is_floating_point() and (t != t.round()).any():
            raise ValueError(f"Expected integer values in {k}")
        data[k] = t.to(DTYPES[k])
    m, p, v = data["modality"], data["event_present"], data["valid_mask"]
    if not p.any(1).all() or not torch.equal(v.any((-1, -2)), p):
        raise ValueError("Each sequence needs events and each present event needs valid pixels.")
    if not torch.equal(m != 0, p) or (m < 0).any() or (m > 2).any():
        raise ValueError("Expected modality 0 padding, 1 S1, 2 S2.")
    if (p[:, 1:] & ~p[:, :-1]).any():
        raise ValueError("Padding must follow all observations.")
    orbit = data["orbit"]
    if ((orbit < 0) | (orbit > 3) | ((m != 1) & (orbit != 0))).any():
        raise ValueError("Only S1 may have an orbit code other than 0.")
    r, a = data["relative_days"], data["absolute_days"]
    if (r[p] > 0).any() or (r[p] < -183).any() or ((r[:, 1:] < r[:, :-1]) & p[:, 1:]).any():
        raise ValueError("Events must be chronological and on or before the target date.")
    day = a * 366.0
    if ((day[p] - day[p].round()).abs() > 0.0001).any() or (day[p].round() < 120).any():
        raise ValueError("Use the zero-based calendar day divided by 366, from May onward.")
    target = day.round() - r
    if (target[p] > 304).any() or ((target != target[:, :1]) & p).any():
        raise ValueError("Inconsistent target date or date beyond the growing season.")
    if not torch.isfinite(data["values"]).all():
        raise ValueError("Pixel values overflow float32.")
    if (data["values"][:, :, :2][(m == 1)] < 0).any():
        raise ValueError("S1 requires nonnegative linear backscatter, not dB.")
    return data


def make_history(events, target):
    """Construct a one-row padded batch for one field and one target date."""
    if not 5 <= target.month <= 10:
        raise ValueError("Use May through October, as in the study.")
    events = sorted(events, key=lambda e: (e.day, e.sensor, e.orbit))
    if not 1 <= len(events) <= 56:
        raise ValueError("Supply 1 to 56 valid events. No automatic truncation.")
    data = {k: torch.zeros((1, 56), dtype=t) for k, t in DTYPES.items()}
    data["values"] = torch.zeros(1, 56, 10, 3, 3)
    data["valid_mask"] = torch.zeros(1, 56, 3, 3, dtype=torch.bool)
    for i, e in enumerate(events):
        if not date(target.year, 5, 1) <= e.day <= target:
            raise ValueError("Event outside May 1 through target date.")
        if e.sensor not in ("S1", "S2") or e.orbit not in (0, 1, 2, 3):
            raise ValueError("Check sensor name and orbit code.")
        c = 2 if e.sensor == "S1" else 10
        pixels = np.asarray(e.pixels, dtype=np.float32)
        valid = np.asarray(e.valid)
        if pixels.shape != (c, 3, 3) or valid.shape != (3, 3) or not np.isin(valid, [0, 1]).all():
            raise ValueError("Check channel order, 3 x 3 patch shape and binary mask.")
        data["values"][0, i, :c] = torch.from_numpy(np.where(valid[None], pixels, 0.0))
        data["valid_mask"][0, i] = torch.as_tensor(valid.astype(bool))
        data["event_present"][0, i] = True
        data["relative_days"][0, i] = (e.day - target).days
        data["absolute_days"][0, i] = (e.day - date(target.year, 1, 1)).days / 366.0
        data["modality"][0, i] = 1 if e.sensor == "S1" else 2
        data["orbit"][0, i] = e.orbit
    return validate_batch(data)


def stack_histories(histories):
    """Concatenate padded outputs of make_history for multiple field–date samples."""
    return validate_batch({k: torch.cat([h[k] for h in histories]) for k in DTYPES})


def read_batch(path):
    """Read only numeric satellite arrays. Ignore any keys outside the input contract."""
    with np.load(path, allow_pickle=False) as f:
        return validate_batch({k: f[k] for k in DTYPES if k in f.files})
