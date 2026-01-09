# BONBID-HIE U-Net Segmentation

## Overview
This project provides a reproducible pipeline for **binary lesion segmentation** of neonatal MRI in the BONBID-HIE dataset using a **2D U-Net**. It supports training, evaluation, and inference with consistent preprocessing, produces test metrics, and generates overlay visualizations for qualitative review.

## Dataset & License
* **Dataset:** BONBID-HIE (Neonatal brain MRI with manual lesion annotations).
* **License:** CC BY-NC-ND 2.5 (dataset). Ensure your usage complies with the dataset terms.

### Official Citation
```bibtex
@dataset{bonbid_hie,
  title     = {BONBID-HIE: Neonatal Brain MRI with Hypoxic Ischemic Encephalopathy Lesions},
  author    = {BONBID-HIE Consortium},
  year      = {2024},
  publisher = {Grand Challenge},
  url       = {https://bonbid-hie.grand-challenge.org/}
}
```

> Replace the citation details above with the official BibTeX provided by the dataset authors if updates are available.

## Repository Structure
```
bonbid-hie-unet/
  configs/
  splits/
  src/
  train.py
  eval.py
  infer.py
  README.md
  pyproject.toml
  uv.lock
```

## Data Preparation
The pipeline expects a patient-level split and NIfTI data layout:
```
<data_root>/
  images/
    <patient_id>.nii.gz
  masks/
    <patient_id>.nii.gz
```
Update `splits/train.json`, `splits/val.json`, and `splits/test.json` with patient IDs. Splits are **patient-level** to avoid leakage.

## Preprocessing
* **Normalization:** Z-score per slice (configurable).
* **Resize:** Each slice is resized to a fixed spatial size (`configs/baseline.yaml`).
* **Mask interpolation:** Nearest-neighbor.

## Class Imbalance Handling
The baseline applies **lesion slice oversampling** plus a **Dice loss**, which is robust to foreground/background imbalance.

## Configuration
All parameters are defined in `configs/*.yaml` and can be adjusted without code changes:
* Data paths
* Image size
* Batch size
* Learning rate
* Epochs
* Loss function params
* Random seed

## Setup
Install dependencies with uv:
```bash
uv sync
```
If `uv.lock` needs regeneration (e.g., after dependency updates), run:
```bash
uv lock
```

## Training
```bash
uv run python train.py --config configs/baseline.yaml
```
* Saves the best model to `artifacts/best_model.pth` (best validation Dice).

## Evaluation
```bash
uv run python eval.py --config configs/baseline.yaml
```
Outputs:
* `reports/metrics_test.json`
* `outputs/overlays/` (first 20 overlay examples)

## Inference
```bash
uv run python infer.py --config configs/baseline.yaml --input <path> --output outputs/demo
```
* `<path>` can be a single NIfTI file or a directory of NIfTI files.
* Saves predicted mask volumes and overlay PNGs.

## Quantitative Results
| Metric | Value |
| --- | --- |
| Dice | TBD |
| IoU | TBD |

Populate this table after running evaluation.

## Qualitative Examples
Overlay images are stored in `outputs/overlays/` and are generated during evaluation.

## Limitations & Future Work
* Baseline uses slice-wise 2D context; consider 3D U-Net or hybrid 2.5D strategies.
* No advanced augmentation is included yet; consider MONAI transforms.
* Update the citation block if the dataset authors release a revised BibTeX.
