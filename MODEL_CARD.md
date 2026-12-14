# SatSSL and SatSSL+GVG model card

[Overview](README.md) · [Pretraining](PRETRAINING.md) · [Weight manifest](weights/manifest.json)

## What the encoders produce

The input is a sequence of valid Sentinel-1 and Sentinel-2 acquisitions for one location through one target date. A spatial Transformer summarizes the pixels of each acquisition. A temporal Transformer contextualizes those summaries using the available history. The mean of its valid, layer-normalized event states gives a 256-dimensional vector.

The release contains a matched pair from seed 42. The study averages scores across three independent runs (42, 43 and 44). Each student has **3,892,992 parameters** and 86 state tensors. Both released files contain floating-point student parameters only. The pretraining predictor, EMA teacher, optimizer, ground-view features and fitted trait readouts are separate from these encoders. The two training variants have identical input and output formats.

## Satellite inputs

Start with registered patches on a 10 m grid. Each event covers 30 × 30 m. Keep the same center across the history.

| Input | Channels in order | Units and preprocessing |
|---|---|---|
| Sentinel-1 | VV, VH | Radiometrically terrain-corrected linear γ⁰. Convert calibrated dB values to linear units before use. |
| Sentinel-2 | B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12 | Level-2A surface reflectance. The study used values scaled by 10⁻⁴. Check whether your provider already applies scaling and offsets. Resample 20 m bands bilinearly to 10 m. |
| Validity | One common mask per event | Exclude invalid pixels, including clouds and cloud shadows in the optical stream. Remove entirely invalid events. Use a separate binary mask and zero-fill invalid values. |

Supply individual acquisitions from May 1 through the requested target date in the same year. Retain distinct same-day orbits. No temporal interpolation is needed. The encoder uses bidirectional attention within the supplied history. For a new target date, rebuild the history and its date offsets before encoding.

### File format

`encode.py` accepts a numeric NumPy `.npz` archive. `make_history` builds a one-row batch with zero padding at the end. `B` is the number of field–date records and `T` is 1 to 56. Data are ordered by day, sensor and orbit.

| Key | Shape | Encoding |
|---|---|---|
| `values` | B × T × 10 × 3 × 3 | float32, channels first. S1 occupies channels 0 and 1, with eight zeros following. |
| `valid_mask` | B × T × 3 × 3 | Boolean. At least one valid pixel for each real acquisition. |
| `event_present` | B × T | Boolean. True for acquisitions, false for padding. |
| `modality` | B × T | 0 for padding, 1 for S1, 2 for S2. |
| `relative_days` | B × T | Integer acquisition day minus target day, always ≤ 0. The encoder internally divides the negated offset by 184. |
| `absolute_days` | B × T | float32, zero-based day since January 1 divided by 366, including non-leap years. |
| `orbit` | B × T | Optional. S1 ascending 1, descending 2, other or unknown 3. Use 0 for omitted orbit metadata, S2 and padding. |

Unlabeled pretraining omitted orbit metadata. Downstream field extraction retained the available orbit codes. The fraction of valid pixels supplies the quality signal. Supply real calendar dates to `make_history` to check the season and reject future events. With an already encoded NPZ the caller is responsible for the calendar year and physical units.

## Evidence and scope

- **Training.** Unlabeled 2021–2025 rice-season histories in Hubei, China. Both variants used the same two satellite streams. SatSSL+GVG also received relational supervision from matched farmer photographs. The footprints of the designated 2025 validation and test fields were excluded from both pretraining streams.
- **Evaluation.** Independent 2025 test fields, downstream county holdouts with a shared frozen encoder, and transfer to 2026. Direct transfer keeps the original readouts. Adaptation and new traits require labeled examples for fitting new readouts.
- **Use elsewhere.** Check sensor calibration, season and spatial resolution. Evaluate on local fields and dates held out from training. A high score across a season does not establish accurate ranking among fields observed on the same date. Other crops, seasons outside the input window and new regions require separate evaluation.
- **Checks.** Each exported state matched its source tensor for tensor. On the 46 validation histories, the released inference path reproduced the archived feature arrays for both released checkpoints using the original CUDA evaluation settings. Small numerical differences are possible on other hardware.

Use [SHA256SUMS](weights/SHA256SUMS) for file checks. The repository supplies the representation learning method and trained encoders. Exact reconstruction of the paper's fitted models and scores additionally requires the study data, sampling plans and downstream fitting procedures.
