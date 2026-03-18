# EuroSAT Satellite Image Classification using ConvNeXt

**Course:** COMP 4360 – Machine Learning
**Authors:** Alexandr Yermakov, M Bhuiyan, Sheikha Tursa Wahed

---

## Overview

This project focuses on adapting and fine-tuning a **ConvNeXt** model (Liu et al., CVPR 2022) for **satellite image classification** using the **EuroSAT All Bands dataset**.

The original ConvNeXt model is trained on **ImageNet-1K** with 3-channel RGB images. In this project, we extend the architecture to handle **13-channel multispectral satellite imagery** and evaluate its performance on land-use classification tasks.

---

## Objectives

- Adapt a pretrained ConvNeXt model to accept **13-channel input**
- Fine-tune the model on the **EuroSAT dataset (27.5k images, 10 classes)**
- Evaluate the impact of **transfer learning** from ImageNet
- Investigate **rotation invariance** in satellite imagery
- Conduct **ablation studies** to analyze model performance

---

## Dataset

**EuroSAT All Bands**

- ~27,000 images
- Resolution: 64×64 (upsampled to 224×224)
- 13 spectral channels (multispectral TIFF)
- 10 land-use classes:
  - Industrial
  - Residential
  - Annual Crop
  - Permanent Crop
  - River
  - Sea & Lake
  - Herbaceous Vegetation
  - Highway
  - Pasture
  - Forest

---

## Methodology

### Model

- **ConvNeXt-Tiny** (pretrained on ImageNet-1K)

### Key Adaptations

- Modify input layer to accept **13 channels**
- Replace classification head (**1000 → 10 classes**)
- Upsample images (**64×64 → 224×224**)
- Apply satellite-specific augmentations (rotation invariance)

---

## Experiments

### Ablation Study 1: Pretraining Impact

- Pretrained ConvNeXt
- Training from scratch
- Frozen backbone

### Ablation Study 2: Rotation Augmentation

- No rotation (baseline)
- Standard ImageNet augmentation
- Satellite-specific rotation augmentation (0°, 90°, 180°, 270°)

---

## Project Structure

```
project-root/
├── data/              # Raw and processed datasets
├── configs/           # Training configurations
├── src/               # Core implementation
├── experiments/       # Experiment runs and logs
├── checkpoints/       # Saved model weights
├── outputs/           # Metrics, plots, predictions
├── scripts/           # Training and utility scripts
├── notebooks/         # Exploration and visualization
├── tests/             # Unit tests
└── docs/              # Reports and documentation
```

---

## Setup

```bash
# Create environment
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate (Windows)

# Install dependencies
pip install -r requirements.txt
```

---

## Usage

### Train model

```bash
python scripts/train.py
```

### Evaluate model

```bash
python scripts/evaluate.py
```

---

## Expected Outcomes

- Evaluate how well **ImageNet pretraining transfers** to satellite imagery
- Understand the importance of **rotation invariance**
- Achieve strong classification performance on EuroSAT

---

## Ethical Considerations

- Dataset bias toward **European geography**
- Potential misuse in **surveillance or land control**
- Computational resource accessibility concerns

---

## References

- Liu, Z. et al. *A ConvNet for the 2020s*, CVPR 2022
- EuroSAT Dataset (Kaggle)

---

## Contributors

- Alexandr Yermakov
- M Bhuiyan
- Sheikha Tursa Wahed

---

