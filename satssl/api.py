"""Load a frozen student encoder from a local, checksummed SafeTensors file."""
from pathlib import Path
import hashlib
import json

from safetensors.torch import load_file
from .encoder import SharedEncoder

WEIGHTS = Path(__file__).resolve().parents[1] / "weights"


def load_encoder(variant="satssl_gvg", seed=42, device="cpu", weights_dir=WEIGHTS):
    """Return the specified frozen 256-dimensional satellite encoder in eval mode."""
    root = Path(weights_dir)
    rows = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    matches = [r for r in rows if (variant, seed) == (r["variant"], r["seed"])]
    if len(matches) != 1 or variant not in ("satssl", "satssl_gvg") or seed != 42:
        raise ValueError("Expected variant satssl or satssl_gvg and seed 42 for this release.")
    item = matches[0]
    path = root / f"{variant}_seed{seed}.safetensors"
    if item["file"] != path.name or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError(f"Invalid weights or SHA-256 mismatch for {path.name}")
    model = SharedEncoder()
    model.load_state_dict(load_file(str(path), device="cpu"), strict=True)
    return model.requires_grad_(False).eval().to(device)
