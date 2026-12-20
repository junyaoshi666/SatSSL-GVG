# Pretraining on your own data

[Overview](README.md) · [Satellite inputs](MODEL_CARD.md#satellite-inputs) · [Training loop](satssl/pretrain.py)

## 1. Prepare two streams

Form eligible satellite histories before selecting batches. Hold out validation and test footprints from both streams. Every training sequence needs at least five valid acquisitions on at least two dates. Masking must leave at least four events across two dates. Paired records also need both sensors.

For each update draw 16 independent satellite histories and 32 histories matched to photographs by area, year and record date. Select one central record and 31 others from distinct areas in the same year within ±7 days of its date. Randomly select 16 of those 32 positions without replacement for the paired self-supervised loss. Reuse batch plans when comparing variants.

```python
import numpy as np
from satssl.pretrain import select_pairs

# dates and areas index the same eligible rows as the satellite and ground arrays.
rng = np.random.default_rng(42)
rows, positions = select_pairs(dates, areas, rng)
```

The first returned row is the center. Use all 32 rows in this order for the unmasked pass and align the ground vectors to those rows. The 16 positions index this batch, not the full catalog. The sampler implements the selection rules for new data. The study's private sample order is not distributed.

## 2. Prepare visual guidance

SatSSL+GVG uses one precomputed visual vector per area and date. Skip photo feature extraction if you have these vectors. Satellite inference and the synthetic examples use only the base requirements.

**Optional dependencies for raw photographs**

In the same environment as the base requirements, install the image libraries only if you plan to extract visual tokens from your own photographs.

```bash
python -m pip install timm torchvision Pillow
```

Obtain [DINOv3 ViT-S/16](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m) separately under the [upstream license](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m/blob/main/LICENSE.md). The satellite checkpoints contain no DINOv3 weights.

**Preparing the visual tokens**

Use the frozen `timm/vit_small_patch16_dinov3.lvd1689m` model in evaluation mode. Resize the shorter edge to 256, take a 224 × 224 center crop, convert RGB to [0, 1], and normalize with mean (0.485, 0.456, 0.406) and SD (0.229, 0.224, 0.225).

```python
from satssl.ground import image_features, fit_pca, aggregate

# backbone is the loaded DINOv3 model and images is the normalized RGB batch.
import torch

backbone.eval()
with torch.no_grad():
    tokens = backbone.forward_features(images)
features = image_features(tokens, num_prefix_tokens=backbone.num_prefix_tokens)
# For multiple batches, concatenate their feature matrices along dimension 0 first.
basis = fit_pca(features)                     # eligible pretraining images only
ground_bank = aggregate(features, groups, basis)
ground = ground_bank[rows]
```

Concatenate the CLS token and mean patch token, excluding all prefix tokens from the mean. Concatenate the feature rows from all image batches before fitting a single centered, unwhitened 768-to-256 PCA projection on the eligible training collection (at least 257 images). `groups` maps each image to its area–date row, starting at zero. Normalize projected vectors, average within each group with equal weights, then normalize again. A group needs at least one image. Image paths, fitted projections and ground vectors remain local.

## 3. Run a training step

```python
from satssl.example import training_batch
from satssl.pretrain import Trainer

independent, paired, positions, ground = training_batch()  # synthetic
trainer = Trainer("satssl_gvg", seed=42, device="cpu")
print(trainer.step(independent, paired, positions, ground))
```

For a training run, instantiate the trainer once and call `step` on successive batches. Use `Trainer("satssl")` and omit the last argument for the satellite baseline. The student and predictor start from random initialization. The student makes a clean paired pass in both variants to match the use of randomness.

### Batch files

```bash
python make_example.py sample_run
python train.py --variant satssl_gvg --batches sample_run/batches --output sample_run/student.safetensors
```

This creates a synthetic one-step model for checking the pipeline. The packaged pretrained weights remain unchanged. For a real run, use your own directory of NPZ files named in step order, for example `00001.npz`, `00002.npz`. The runner processes the files once in lexical order and schedules learning over that number of steps. For larger datasets, stream prepared batches directly to `Trainer.step` to avoid materializing repeated data. `Trainer.save_encoder` writes only the student parameters. Load a custom file with `SharedEncoder().load_state_dict` using `safetensors.torch.load_file` and set the encoder to evaluation mode.

| NPZ entry | Required contents |
|---|---|
| `independent_` + each satellite key | 16 histories in the [model format](MODEL_CARD.md#file-format) |
| `paired_` + each satellite key | 32 histories, same input format |
| `positions` | 16 unique zero-based integer row indices |
| `area` | 32 distinct local group codes |
| `date` and `center` | 32 ISO target dates and one scalar ISO center date as NumPy Unicode strings |
| `ground` | 32 × 256 float32 vectors, required only with GVG |

## 4. Match the optimization settings

| Component | Study setting |
|---|---|
| Encoder | Width 256, eight heads, one spatial layer, four temporal layers, dropout 0.1 |
| Context prediction | Two cross-attention blocks. The target is the EMA teacher's complete event state. |
| Masks | Temporal 60%, modality 20%, spatial 20%, with validity checks and fallbacks in [masking.py](satssl/masking.py) |
| Loss | Equal average of independent and paired masked losses, plus the weighted GVG loss for the guided model |
| GVG | Cosine neighborhoods, temperature 0.10, ground cost (1 − cosine similarity) / 2 clipped to [0, 1], 31 nonanchor candidates, debiased Sinkhorn divergence, ε = 0.05, 100 log-domain iterations |
| Optimizer | AdamW, weight decay 0.05, gradient norm cap 1, 18,492 updates |
| Schedule | Linear warm-up over 5% of updates to 10⁻⁴, cosine decay to 10⁻⁶. EMA momentum increases from 0.996 to 0.9999. |
| Guidance weight | Linear ramp over 10% of updates to 0.33419320136226477 |
| Precision | CUDA bfloat16 autocast for student passes, float32 for the teacher and transport. CPU examples use float32. |

For new data, recalibrate the guidance weight if gradient magnitudes differ. At a stabilized satellite checkpoint, compute the encoder gradient norm for each unweighted objective on each of the same 200 unlabeled batches. The study used 0.4 times the median satellite norm divided by the median ground norm. Set `--guidance-max` or `guidance_max` explicitly for a different calibration. The included value uses the study calibration.

The tests cover local feature extraction, input and pairing checks, ground projection, guidance gradients, both optimization paths, weight checksums and student export. Exact retraining also depends on the original inputs and sample sequence.
