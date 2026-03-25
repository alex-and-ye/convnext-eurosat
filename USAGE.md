# Usage Guide

Complete guide for running ConvNeXt training and ablation studies on EuroSAT.

## Table of Contents

1. [Setup](#setup)
2. [Data Preprocessing](#data-preprocessing)
3. [Training Models](#training-models)
4. [Running Ablation Studies](#running-ablation-studies)
5. [Evaluation](#evaluation)
6. [Visualization](#visualization)

---

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

This will install:
- PyTorch and torchvision
- timm (for pretrained ConvNeXt models)
- scikit-learn (for metrics)
- matplotlib and seaborn (for visualization)
- Other utilities (numpy, pandas, tqdm, etc.)

### 2. Verify Installation

Test that all components work:

```bash
# Test model creation
python -c "from src.models.convnext_eurosat import create_convnext_eurosat; create_convnext_eurosat(pretrained=False)"

# Test dataset loader
python -c "from src.datasets.eurosat import EuroSATDataset; print('Dataset loader OK')"

# Test transforms
python -c "from src.transforms.augmentation import get_train_transforms; print('Transforms OK')"
```

---

## Data Preprocessing

Before training, you must preprocess the raw EuroSAT data.

### Run Preprocessing Script

```bash
python scripts/preprocess_dataset.py \
  --data-root data \
  --splits-dir data/splits \
  --raw-dir data/raw \
  --processed-dir data/processed/cache_224 \
  --target-size 224 \
  --stats-out data/processed/normalization_stats_train.json
```

**What this does:**
1. Computes per-channel mean/std from training data (13 channels)
2. Resizes images from 64×64 to 224×224
3. Caches resized images as `.npy` files
4. Saves normalization statistics to JSON

**Expected output:**
```
data/processed/
├── cache_224/
│   ├── AnnualCrop/
│   ├── Forest/
│   ├── ... (all 10 classes)
└── normalization_stats_train.json
```

### Verify Data Splits

```bash
python scripts/verify_split_files.py \
  --data-root data \
  --splits-dir data/splits \
  --raw-dir data/raw
```

---

## Training Models

### Quick Start: Train Baseline Model

```bash
python scripts/train.py --experiment baseline
```

This will:
- Load ConvNeXt-Tiny with ImageNet pretrained weights
- Adapt input layer to 13 channels
- Replace classification head (10 classes)
- Train for 40 epochs with default hyperparameters
- Save checkpoints and results to `experiments/`

### Training Options

#### 1. Train from Scratch (No Pretrained Weights)

```bash
python scripts/train.py --experiment scratch
```

#### 2. Train with Frozen Backbone

```bash
python scripts/train.py --experiment frozen
```

Only trains the classification head; all other layers are frozen.

#### 3. Custom Configuration

```bash
python scripts/train.py \
  --experiment custom \
  --epochs 50 \
  --batch-size 128 \
  --lr 1e-4 \
  --weight-decay 0.05 \
  --scheduler cosine_with_warmup \
  --warmup-epochs 3 \
  --augmentation satellite \
  --device cuda
```

### Command Line Arguments

```
Training Configuration:
  --experiment {baseline,scratch,frozen,custom}  Experiment type
  --epochs EPOCHS                                Number of epochs (default: 40)
  --batch-size BATCH_SIZE                        Batch size (default: 64)
  --lr LR                                        Learning rate (default: 1e-4)
  --weight-decay WEIGHT_DECAY                    Weight decay (default: 0.05)
  --scheduler {cosine,cosine_with_warmup,step,none}
                                                  Learning rate scheduler
  --warmup-epochs WARMUP_EPOCHS                  Warmup epochs for cosine_with_warmup

Model Configuration:
  --pretrained                                   Use pretrained weights
  --no-pretrained                                Don't use pretrained weights
  --freeze-backbone                              Freeze backbone layers

Data Configuration:
  --augmentation {satellite,standard,none}       Augmentation mode
  --data-root DATA_ROOT                          Data root directory
  --num-workers NUM_WORKERS                      Number of data loading workers

Training Settings:
  --device {cuda,cpu}                            Device to train on
  --no-amp                                       Disable mixed precision training
  --seed SEED                                    Random seed

Paths:
  --checkpoint-dir CHECKPOINT_DIR                Checkpoint directory
  --output-dir OUTPUT_DIR                        Output directory

Resume/Evaluation:
  --resume RESUME                                Resume from checkpoint
  --eval-only                                    Only evaluate, don't train
  --eval-checkpoint EVAL_CHECKPOINT              Checkpoint to evaluate
```

---

## Running Ablation Studies

### Run All Ablations Automatically

```bash
python scripts/run_ablations.py --all
```

This runs:
1. **A1.1 - ImageNet Pretrained:** Full fine-tuning with pretrained weights
2. **A1.2 - Train from Scratch:** Random initialization, no pretrained weights
3. **A1.3 - Frozen Backbone:** Only train classification head

### Run Specific Ablations

```bash
# Run only A1.1 and A1.2
python scripts/run_ablations.py --ablation a1.1 a1.2

# Run A1.3 only
python scripts/run_ablations.py --ablation a1.3
```

### Customize Ablation Parameters

```bash
python scripts/run_ablations.py \
  --all \
  --epochs 50 \
  --batch-size 128 \
  --device cuda \
  --num-workers 8
```

### Generate Comparison Report Only

If you've already trained all models:

```bash
python scripts/run_ablations.py --compare-only
```

This generates:
- `experiments/comparison/ablation_comparison.json` - Numerical comparison
- `experiments/comparison/ablation_comparison.png` - Bar chart comparison

---

## Evaluation

### Evaluate a Trained Model

```bash
python scripts/train.py \
  --eval-only \
  --eval-checkpoint checkpoints/baseline_YYYYMMDD_HHMMSS/best_model.pth \
  --experiment baseline
```

### What Gets Evaluated

- Overall accuracy on test set
- Per-class accuracy
- Confusion matrix
- Classification report (precision, recall, F1)

### Output Files

```
experiments/{experiment_name}/
├── {run_name}_results.json              # Metrics in JSON format
├── {run_name}_predictions.npz           # Predictions and probabilities
├── {run_name}_confusion_matrix.csv      # Confusion matrix as CSV
├── {run_name}_confusion_matrix.png      # Confusion matrix heatmap
├── {run_name}_confusion_matrix_normalized.png
├── {run_name}_per_class_accuracy.png    # Per-class accuracy bar chart
└── {run_name}_training_curves.png       # Loss and accuracy curves
```

---

## Visualization

All visualizations are automatically generated after training and evaluation.

### Training Curves

Shows loss and accuracy for train and validation sets over epochs.

Location: `experiments/{experiment_name}/{run_name}_training_curves.png`

### Confusion Matrix

- **Raw counts:** `{run_name}_confusion_matrix.png`
- **Normalized:** `{run_name}_confusion_matrix_normalized.png`

### Per-Class Accuracy

Bar chart showing accuracy for each of the 10 land-use classes.

Location: `experiments/{experiment_name}/{run_name}_per_class_accuracy.png`

### Experiment Comparison

Compare multiple experiments side-by-side.

Location: `experiments/comparison/ablation_comparison.png`

---

## Directory Structure After Training

```
resnext-eurosat/
├── checkpoints/
│   ├── baseline_YYYYMMDD_HHMMSS/
│   │   ├── best_model.pth
│   │   ├── checkpoint_epoch_5.pth
│   │   ├── checkpoint_epoch_10.pth
│   │   └── training_history.json
│   ├── ablation_a1.2_scratch_YYYYMMDD_HHMMSS/
│   └── ablation_a1.3_frozen_YYYYMMDD_HHMMSS/
├── experiments/
│   ├── baseline_YYYYMMDD_HHMMSS/
│   │   ├── baseline_YYYYMMDD_HHMMSS_results.json
│   │   ├── baseline_YYYYMMDD_HHMMSS_predictions.npz
│   │   ├── baseline_YYYYMMDD_HHMMSS_confusion_matrix.png
│   │   ├── baseline_YYYYMMDD_HHMMSS_per_class_accuracy.png
│   │   ├── baseline_YYYYMMDD_HHMMSS_training_curves.png
│   │   └── config.json
│   ├── ablation_a1.2_scratch_YYYYMMDD_HHMMSS/
│   ├── ablation_a1.3_frozen_YYYYMMDD_HHMMSS/
│   └── comparison/
│       ├── ablation_comparison.json
│       └── ablation_comparison.png
└── ...
```

---

## Tips and Best Practices

### GPU Memory

If you run out of GPU memory:
- Reduce batch size: `--batch-size 32`
- Disable mixed precision: `--no-amp`

### Training Speed

To speed up training:
- Increase batch size if GPU allows: `--batch-size 128`
- Use more workers: `--num-workers 8`
- Enable mixed precision (default)

### Cosine Warmup

For smoother optimization during the first few epochs, you can use cosine decay with linear warmup:

```bash
python scripts/train.py \
  --experiment baseline \
  --batch-size 32 \
  --scheduler cosine_with_warmup \
  --warmup-epochs 3 \
  --device cuda
```

This linearly warms the learning rate from 10% of the base LR to the full LR, then applies cosine decay for the remaining epochs.

### Reproducibility

Set a fixed random seed:
```bash
python scripts/train.py --experiment baseline --seed 42
```

### Early Stopping

Training automatically stops if validation accuracy doesn't improve for 10 epochs.

To change this, modify `configs/baseline_config.py`:
```python
early_stopping_patience: int = 15  # Wait 15 epochs instead of 10
```

### Resuming Training

If training is interrupted:
```bash
python scripts/train.py \
  --experiment baseline \
  --resume checkpoints/baseline_YYYYMMDD_HHMMSS/checkpoint_epoch_20.pth
```

---

## Troubleshooting

### Issue: "File not found" errors during training

**Solution:** Make sure you ran the preprocessing script first:
```bash
python scripts/preprocess_dataset.py --data-root data --splits-dir data/splits --raw-dir data/raw --processed-dir data/processed/cache_224 --target-size 224 --stats-out data/processed/normalization_stats_train.json
```

### Issue: CUDA out of memory

**Solution:** Reduce batch size:
```bash
python scripts/train.py --experiment baseline --batch-size 32
```

### Issue: Slow data loading

**Solution:** Increase number of workers:
```bash
python scripts/train.py --experiment baseline --num-workers 8
```

### Issue: ImportError for timm or torch

**Solution:** Install dependencies:
```bash
pip install -r requirements.txt
```

---

## Next Steps

1. **Run baseline training:**
   ```bash
   python scripts/train.py --experiment baseline
   ```

2. **Run all ablations:**
   ```bash
   python scripts/run_ablations.py --all
   ```

3. **Analyze results:**
   - Check `experiments/comparison/ablation_comparison.png`
   - Review per-class accuracy plots
   - Examine confusion matrices

4. **Write report:**
   - Use metrics from `experiments/{experiment_name}/{run_name}_results.json`
   - Include visualizations from `experiments/` directory
   - Compare baseline vs. scratch vs. frozen backbone

---

## Questions?

- Check the main README: `README.md`
- Review configuration: `configs/baseline_config.py`
- Examine example scripts: `scripts/train.py`
