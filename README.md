---
title: Steel Surface Defect Detector
emoji: 🔍
colorFrom: blue
colorTo: gray
sdk: streamlit
sdk_version: 1.40.0
app_file: app.py
pinned: false
---

# Steel Surface Defect Detector

Segments four defect classes (`defect_a`-`defect_d`) on 128x800 grayscale steel-surface images.

**Model:** weighted ensemble of SegFormer B4 / B2 / B0 (weights 0.25 / 0.25 / 0.50), flip test-time augmentation,
per-class thresholds `[0.5, 0.35, 0.5, 0.5]` and minimum blob areas `[20, 100, 0, 50]` tuned on validation.
Validation Dice: **0.923** (predict-nothing baseline 0.842). Kaggle public score: 0.66.

## Usage
Upload an image (or pick a sample). The app shows the original, the defect overlay, a per-class summary
(area, coverage, confidence), probability maps, and lets you download the overlay.

## Files
- `app.py` - Streamlit app
- `models/` - `segformer_b0.pt`, `segformer_b2.pt`, `segformer_b4.pt` (from the Kaggle notebook output)
- `samples/` - optional example images
