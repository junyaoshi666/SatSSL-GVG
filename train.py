"""Train on batches supplied by the user or run a single synthetic CPU update."""
import argparse
from datetime import date
from pathlib import Path

import numpy as np
import torch

from satssl.example import training_batch
from satssl.inputs import DTYPES, validate_batch
from satssl.pretrain import Trainer, STEPS, GUIDANCE_MAX


def load_step(path, guided):
    """Read paired and independent histories from a preassembled NPZ batch."""
    with np.load(path, allow_pickle=False) as f:
        def stream(prefix):
            return validate_batch({k: f[prefix + k] for k in DTYPES if prefix + k in f.files})
        independent = stream("independent_")
        paired = stream("paired_")
        area, days = f["area"], f["date"]
        if area.shape != (32,) or len(np.unique(area)) != 32:
            raise ValueError("Expected 32 distinct local area codes.")
        center = date.fromisoformat(str(f["center"].item()))
        if days.shape != (32,):
            raise ValueError("Expected one target date per paired record.")
        for i, token in enumerate(days):
            target = date.fromisoformat(str(token))
            if target.year != center.year or abs((target - center).days) > 7:
                raise ValueError("Select target dates in the same year within seven days of center.")
            t = (target - date(target.year, 1, 1)).days
            absolute = (paired["absolute_days"][i] * 366).round().long()
            starts = (date(target.year, 5, 1) - date(target.year, 1, 1)).days
            present = paired["event_present"][i]
            if (not 5 <= target.month <= 10 or (absolute[present] < starts).any()
                    or ((absolute - paired["relative_days"][i])[present] != t).any()):
                raise ValueError("Paired target dates must agree with acquisition metadata.")
        return independent, paired, f["positions"], f["ground"] if guided else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=["satssl", "satssl_gvg"], default="satssl_gvg")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batches", type=Path, help="Directory of prepared NPZ steps")
    parser.add_argument("--output", type=Path, help="New student .safetensors file")
    parser.add_argument("--guidance-max", type=float, default=GUIDANCE_MAX)
    parser.add_argument("--fp32", action="store_true", help="Disable CUDA bfloat16")
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(2)
    if not args.batches:
        if args.output:
            parser.error("The synthetic example does not export weights.")
        trainer = Trainer(args.variant, args.seed, args.device, STEPS, args.guidance_max,
                          bf16=False if args.fp32 else None)
        data = training_batch()
        print("Synthetic update", trainer.step(*data[:3], ground=data[3] if args.variant == "satssl_gvg" else None))
        return
    files = sorted(args.batches.glob("*.npz"))
    if not files or not args.output or args.output.exists() or args.output.suffix != ".safetensors":
        parser.error("Provide a nonempty batch directory and a new --output model.safetensors.")
    trainer = Trainer(args.variant, args.seed, args.device, len(files), args.guidance_max,
                      bf16=False if args.fp32 else None)
    for path in files:
        metrics = trainer.step(*load_step(path, args.variant == "satssl_gvg"))
        if metrics["step"] == 1 or metrics["step"] % 100 == 0 or metrics["step"] == len(files):
            print(metrics, flush=True)
    trainer.save_encoder(args.output)


if __name__ == "__main__":
    main()
