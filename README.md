# Fatty Liver Regression

A deep learning research pipeline for predicting biopsy-confirmed hepatic steatosis (liver fat percentage) from abdominal CT imaging combined with clinical and laboratory data. The model regresses a continuous fat percentage (0–70%) using liver/spleen CT crops fused with tabular patient features (age, sex, alcohol use, diabetes, hypertension, AST, ALT, protein, albumin, cholesterol, glucose).

## Overview

- **Task**: regression (optionally classification) of liver steatosis grade against pathologist biopsy readings, evaluated on an internal test set plus two held-out cohorts (an external cohort and a temporal "after 2022" split).
- **Inputs**: 3D CT volumes (liver + spleen masked regions) and structured clinical/lab variables.
- **Architectures**: 3D anisotropic Diffusion-UNet backbone, optionally fused with tabular data via an FT-Transformer module.

## Installation

Requires Python ≥3.10 and a CUDA-capable GPU for training.

**Using [uv](https://github.com/astral-sh/uv) (recommended, matches `pyproject.toml`):**

```bash
uv sync
```

## Usage

### Training

```bash
python main.py
```

Override any config value using Hydra's dotted syntax, e.g.:

```bash
python main.py model_arch=diff_unet_3d_with_STiL training.epochs=50 optimizer.lrate=1e-4 data.train.label_key=biopsy_avg
```

### Multi-GPU training (DDP)

```bash
accelerate launch --config_file configs/accelerate/ddp.yaml main.py
```

### Inference / evaluation

Set `inference=true` and point `model_path` at a checkpoint:

```bash
python main.py inference=true model_path=/path/to/checkpoint.pth
```

This loads the checkpoint, runs evaluation over the `test`, `test-external`, and `test-after_2022` splits, and writes prediction logs, scatter plots, and feature-importance charts to `<ckpt_save_dir>/inference`.

## Disclaimer

This code is provided for research purposes only. It is not intended for clinical diagnosis or treatment decisions. Any datasets, model weights, or results referenced by the configuration are not distributed with this repository.
