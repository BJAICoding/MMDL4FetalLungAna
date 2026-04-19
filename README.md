# MMDL4FetalLungAna

This repository contains the code prepared for the paper "Multimodal Deep Learning Fusion Model for Fetal Lung Development in GDM and PE".

If you use uv, run `uv sync` in this directory first, then prefix the commands below with `uv run`, for example `uv run python train.py ...`.

## Directory Structure

```text
.
├── README.md
├── train.py
└── src/
    ├── __init__.py
    ├── config.py
    ├── data_utils.py
    ├── dataset.py
    ├── metrics.py
    ├── model.py
    ├── trainer.py
    └── transforms.py
```

## Training

```bash
python train.py \
  --data-root /path/to/datasets/radiomics \
  --species rat \
  --stage late_gestation \
  --modality multimodal \
  --backbone-source dinov3 \
  --dinov3-checkpoint /path/to/dinov3_vitb16_checkpoint.pth \
  --image-size 224 \
  --batch-size 8 \
  --epochs 10 \
  --learning-rate 1e-4 \
  --weight-decay 1e-4 \
  --num-workers 4 \
  --seed 42 \
  --device cuda \
  --output-dir /path/to/results/rat_late_gestation_multimodal
```

## Transfer Training

```bash
python train.py \
  --data-root /path/to/datasets/radiomics \
  --species human \
  --stage early_trimester \
  --modality us \
  --backbone-source dinov3 \
  --transfer-encoder /path/to/best_image_encoder.pt \
  --freeze-image-encoder \
  --unfreeze-last-n-blocks 0 \
  --image-size 224 \
  --batch-size 8 \
  --epochs 10 \
  --learning-rate 1e-4 \
  --weight-decay 1e-4 \
  --num-workers 4 \
  --seed 42 \
  --device cuda \
  --output-dir /path/to/results/human_early_trimester_transfer
```