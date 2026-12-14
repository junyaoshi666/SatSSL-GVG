"""Write a synthetic inference archive and a single pretraining batch into a fresh directory."""
import argparse
from pathlib import Path

import numpy as np

from satssl.example import history, training_batch


def build(directory):
    directory.mkdir(exist_ok=False, parents=True)
    (directory / "batches").mkdir()
    np.savez_compressed(directory / "history.npz", **{k: v.numpy() for k, v in history().items()})
    a, b, pos, g = training_batch()
    data = {prefix + k: t.numpy() for prefix, x in
            (("independent_", a), ("paired_", b)) for k, t in x.items()}
    data.update(area=np.arange(32), date=[f"2025-07-{15 + i % 15}" for i in range(32)],
                center="2025-07-22", positions=pos.numpy(), ground=g.numpy())
    np.savez_compressed(directory / "batches" / "00001.npz", **data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    build(parser.parse_args().directory)
