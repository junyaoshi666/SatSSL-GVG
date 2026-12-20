# SatSSL + GVG · Crop monitoring from satellite time series

**[Get weights](#pretrained-encoders) · [Quick start](#run-on-a-cpu) · [Study results](#what-changes-with-ground-view-guidance) · [Pretraining](PRETRAINING.md) · [Model card](MODEL_CARD.md) · [中文](README.zh-CN.md)**

**Sentinel-1 + Sentinel-2**  ·  **256 features**  ·  **2 matched encoders**  ·  **Satellite-only inference**

Extract a 256-dimensional representation for a field and target date from irregular Sentinel-1 and Sentinel-2 observations. Both encoders run on satellite data alone. Farmer photographs guide one variant during pretraining.

![The spatial and temporal encoder, masked satellite prediction, ground-view guidance and trait-specific readouts](figures/framework.png)

*A single satellite encoder learns from two views during pretraining. At deployment, a separate readout maps the satellite representation to each trait.*

## Pretrained encoders

| Encoder | Satellite objective | Additional training signal | Download · seed 42 |
|---|---|---|---|
| `satssl` | Predict masked event states | None | [42](weights/satssl_seed42.safetensors) |
| `satssl_gvg` | Predict masked event states | Geometry-aware ground-view neighborhood alignment | [42](weights/satssl_gvg_seed42.safetensors) |

Start with `satssl_gvg` for feature extraction. Both checkpoints come from the same experimental run index (seed 42). Fit a separate readout for each. The paper reports averages over three seeds (42, 43 and 44). The released pair lets you compare the two pretraining strategies and use them with new field measurements.

## Check the release

The [weight manifest](weights/manifest.json) and [checksums](weights/SHA256SUMS) identify both frozen encoders. The CPU commands below check that each encoder loads and produces a finite embedding. The [pretraining examples](#pretraining) run one synthetic update per variant. No field data, photographs or sign-in are needed.

The reported scores average three seeds (42, 43 and 44). This release provides the matched seed-42 pair. Reproducing the field scores also requires the study observations, splits and fitted trait readouts. The synthetic examples check the implementation and do not estimate field accuracy.

## Run on a CPU

Use a fresh Python environment. If you already downloaded the full repository, open its root directory and skip the first two commands. Python 3.12 is recommended. Install the PyTorch build appropriate for your machine if needed.

```bash
git clone https://github.com/junyaoshi666/SatSSL-GVG.git
cd SatSSL-GVG
python -m pip install -r requirements.txt
python encode.py --variant satssl_gvg --seed 42
python encode.py --variant satssl --seed 42
python -m unittest discover -s tests -v
```

The examples generate synthetic observations locally and print a `(1, 256)` embedding shape. After dependencies are installed, inference and tests require no network access. The loader verifies the chosen file against the local [manifest](weights/manifest.json) and checks all parameter names and sizes.

## Encode your own fields

Read the [input specification](MODEL_CARD.md#satellite-inputs) before using real observations. A history contains dated, quality-screened 3 × 3 patches on a 10 m grid. Keep S1 in linear units and S2 in surface reflectance units. Replace the two illustrative arrays below with your own patch values.

```python
from datetime import date
import numpy as np
import torch
from satssl import Event, make_history, load_encoder

valid = np.ones((3, 3), dtype=bool)
vv_vh = np.full((2, 3, 3), 0.08, dtype="float32")
reflectance = np.full((10, 3, 3), 0.20, dtype="float32")
events = [
    Event(date(2025, 6, 3), "S1", vv_vh, valid, orbit=1),
    Event(date(2025, 6, 9), "S2", reflectance, valid),
]
x = make_history(events, target=date(2025, 6, 12))
encoder = load_encoder("satssl_gvg", seed=42)
with torch.inference_mode():
    z = encoder(x)["shared_state"]  # shape [1, 256]
```

Use `stack_histories([x1, x2, ...])` for several field–date records. Each output row corresponds to the same input row. You can also run the complete file workflow on a synthetic archive.

```bash
python make_example.py demo
python encode.py --input demo/history.npz --output demo/features.npy --variant satssl_gvg --seed 42
```

Choose a fresh directory and output filename each time. To use a GPU, append `--device cuda` to the encoding command.

### From embeddings to traits

Fit a separate regressor such as a random forest for each trait on rows with valid measurements. Keep all dates for a field in the same partition and group overlapping footprints before splitting. Use only training data to fit preprocessing and readouts. To estimate a new trait, supply measurements of that trait. A new encoder or seed requires a newly fitted readout because feature coordinates can differ.

## What changes with ground-view guidance?

With six labeled training fields, SatSSL+GVG achieved a **Macro R² of 0.574** across seven rice traits. This comparison used the same 2025 field split and random forest readouts for each representation.

| Training fields | SatSSL | Direct feature alignment | SatSSL + GVG |
|---|---:|---:|---:|
| 6 of 120 (5%) | 0.444 | 0.501 | **0.574** |
| 12 of 120 (10%) | 0.531 | 0.592 | **0.638** |
| 120 of 120 (100%) | 0.732 | 0.756 | **0.767** |

*For each seed, Macro R² is the unweighted mean of the seven trait-specific test R² values. The table reports the average across three seeds. The label budget counts fields used to fit the readout. Direct feature alignment is a comparison model in the study.*

![Test accuracy across label budgets, readouts and guidance strategies](figures/label_efficiency.png)

The upper panels show the response of each trait to the number of labeled fields. The lower panels compare public representations, matched guidance controls and trait-specific gains over SatSSL.

### From fields to regional patterns

The study surveyed 170 rice fields in ten areas of Hubei, China, in 2025 and 52 locations in three areas in 2026. The 2025 model transferred directly to the following season with a Macro R² of 0.518 across six shared traits. New readouts fitted on 2026 measurements extended the frozen encoder to plant height and organ fresh weights.

![Retrospective maps of development, aboveground biomass, leaf area and leaf nitrogen across Hubei on four dates in 2025](figures/regional_estimates.png)

*Each row follows one trait from June to September 2025. The rice distribution mask defines the display extent. These retrospective estimates illustrate spatial variation. Map lines delineate study areas and do not necessarily depict accepted national boundaries.*

## Pretraining

```bash
python train.py --variant satssl
python train.py --variant satssl_gvg
```

These commands start fresh students and run one synthetic update. See [Pretraining](PRETRAINING.md) for the masking, paired records, ground feature preparation, optimizer schedule and a complete input example. The public runner consumes prepared data and includes no field measurements, image collections, site identifiers or study-specific training plans.

## Scope and attribution

This code accompanies *Learning transferable satellite representations for crop trait estimation through self-supervision and training-time ground-view guidance* by Junyao Shi, Liangsheng Shi, Wenqi Du, Haoran Zhang, Hao Liu, Chenye Su, Yujie Wang and Xukun Ding. When referring to the model, identify the variant, seed and weight checksum. See the [model card](MODEL_CARD.md) for intended use and evaluation conditions.

Project data management requirements restrict release of the full study dataset. Requests for eligible field measurements and experimental results should be directed to the corresponding authors. Obtain the [DINOv3 visual backbone](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m) separately under its [provider’s terms](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m/blob/main/LICENSE.md) if you are extracting features from photographs. The released satellite encoders run without it.
