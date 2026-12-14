"""Generate one frozen 256-D satellite vector per field and target date."""
import argparse
from pathlib import Path

import numpy as np
import torch

from satssl import load_encoder, read_batch
from satssl.example import history


@torch.inference_mode()
def encode(model, data, batch_size=32):
    if batch_size < 1:
        raise ValueError("batch-size must be positive.")
    device = next(model.parameters()).device
    blocks = []
    for i in range(0, len(data["values"]), batch_size):
        x = {k: v[i:i + batch_size].to(device) for k, v in data.items()}
        blocks.append(model(x)["shared_state"].cpu())
    z = torch.cat(blocks)
    if not torch.isfinite(z).all():
        raise ValueError("Non-finite embeddings. Check numeric scale and masks.")
    return z.numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Model-ready NPZ. Omit for the synthetic example.")
    parser.add_argument("--output", type=Path, help="New NPY file for the features")
    parser.add_argument("--variant", choices=["satssl", "satssl_gvg"], default="satssl_gvg")
    parser.add_argument("--seed", type=int, choices=[42], default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.input and not args.output:
        parser.error("Specify --output features.npy for a real input.")
    if args.output and args.output.suffix != ".npy":
        parser.error("Use a new .npy output file.")
    data = read_batch(args.input) if args.input else history()
    model = load_encoder(args.variant, args.seed, args.device)
    z = encode(model, data, args.batch_size)
    print(args.variant, args.seed, "supplied data" if args.input else "synthetic example", z.shape)
    if args.output:
        with args.output.open("xb") as f:
            np.save(f, z, allow_pickle=False)
    else:
        print("First five components:", z[0, :5])


if __name__ == "__main__":
    main()
