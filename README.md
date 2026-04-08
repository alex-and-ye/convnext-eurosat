# EuroSAT Satellite Image Classification with ConvNeXt

**Course:** COMP 4360 - Machine Learning
**Authors:** Alexandr Yermakov, M Bhuiyan, Sheikha Tursa Wahed

This repository fine-tunes a ConvNeXt model for 13-channel EuroSAT multispectral image classification. The workflow is:

1. Set up the Python environment.
2. Download the EuroSAT All Bands data and prepare split files.
3. Preprocess TIFF images into cached `.npy` tensors and compute normalization stats.
4. Train a model or run ablations.
5. Evaluate a saved checkpoint on the test split.

## Project layout

```text
resnext-eurosat/
├── configs/
├── scripts/
├── src/
├── checkpoints/
├── experiments/
├── data/
│   ├── raw/
│   ├── processed/
│   └── splits/
└── requirements.txt
```

## 1. Set up the environment

Create and activate a virtual environment, then install dependencies.

```bash
python -m venv .venv
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Optional quick sanity checks:

```bash
python -c "from src.models.convnext_eurosat import create_convnext_eurosat; create_convnext_eurosat(pretrained=False); print('Model OK')"
python -c "from src.datasets.eurosat import EuroSATDataset; print('Dataset loader import OK')"
```

## 2. Download and organize the data

This repository expects the **EuroSAT All Bands** dataset as multispectral TIFF files. There is no built-in downloader, so download the dataset manually, extract it, and place the class folders under `data/raw/`.

Recommended steps:

1. Download the EuroSAT All Bands dataset from https://www.kaggle.com/datasets/apollo2506/eurosat-dataset
2. Extract the archive locally.
3. Copy the extracted class folders into `data/raw/` so the TIFF files end up at paths like `data/raw/AnnualCrop/AnnualCrop_1.tif`.
4. Place the split CSV files in `data/splits/`.

Expected raw data layout:

```text
data/
└── raw/
    ├── AnnualCrop/
    ├── Forest/
    ├── HerbaceousVegetation/
    ├── Highway/
    ├── Industrial/
    ├── Pasture/
    ├── PermanentCrop/
    ├── Residential/
    ├── River/
    └── SeaLake/
```

The training code also expects split CSV files in `data/splits/`:

```text
data/
└── splits/
    ├── train.csv
    ├── validation.csv
    └── test.csv
```

Each CSV must contain these columns:

```text
Filename,Label,ClassName
AnnualCrop/AnnualCrop_1.tif,0,AnnualCrop
```

Before preprocessing, verify that every file referenced by the split CSVs exists under `data/raw/`:

```bash
python scripts/verify_split_files.py --splits-dir data/splits --raw-dir data/raw
```

## 3. Preprocess the data

Run the preprocessing script to:

- compute per-channel normalization statistics from the training split
- resize images from `64x64` to `224x224`
- cache resized arrays as `.npy` files for faster training

```bash
python scripts/preprocess_dataset.py \
  --data-root data \
  --splits-dir data/splits \
  --raw-dir data/raw \
  --processed-dir data/processed/cache_224 \
  --target-size 224 \
  --stats-out data/processed/normalization_stats_train.json
```

Expected outputs:

```text
data/
└── processed/
    ├── cache_224/
    │   ├── AnnualCrop/
    │   ├── Forest/
    │   └── ...
    └── normalization_stats_train.json
```


## 4. Run the training loop

### Baseline training

```bash
python scripts/train.py --experiment baseline
```

This uses the default configuration in `configs/baseline_config.py`:

- ConvNeXt-Tiny backbone
- ImageNet-pretrained weights
- 13-channel input adaptation
- satellite augmentation
- automatic test-set evaluation at the end of training

### Other training modes

Train from scratch:

```bash
python scripts/train.py --experiment scratch
```

Train with a frozen backbone:

```bash
python scripts/train.py --experiment frozen
```

Example custom run:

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

Useful flags:

- `--data-root data`
- `--num-workers 8`
- `--seed 42`
- `--no-amp`
- `--resume checkpoints/<run_name>/checkpoint_epoch_XX.pth`

Training outputs:

- checkpoints in `checkpoints/<run_name>/`
- metrics and plots in `experiments/<run_name>/`
- saved config in `experiments/<run_name>/config.json`

## 5. Run inference/evaluation

There is no separate evaluation script in this repository. Use `scripts/train.py` in evaluation-only mode with a saved checkpoint.

Example for a trained baseline checkpoint:

```bash
python scripts/train.py \
  --experiment baseline \
  --eval-only \
  --eval-checkpoint checkpoints/<run_name>/best_model.pth
```

If you are evaluating a scratch or frozen run, use the matching experiment type:

```bash
python scripts/train.py --experiment scratch --eval-only --eval-checkpoint checkpoints/<run_name>/best_model.pth
python scripts/train.py --experiment frozen --eval-only --eval-checkpoint checkpoints/<run_name>/best_model.pth
```

Evaluation writes outputs to `experiments/evaluation/`, including:

- overall accuracy
- per-class accuracy
- confusion matrix
- classification report data
- prediction artifacts and plots

## Optional: run the ablation suite

Run all configured ablations:

```bash
python scripts/run_ablations.py --ablation all
```

Run only selected ablations:

```bash
python scripts/run_ablations.py --ablation a1.1 a1.2 a1.3
python scripts/run_ablations.py --ablation a2.1 a2.2 a2.3
```

Generate only the comparison report after runs already exist:

```bash
python scripts/run_ablations.py --compare-only --ablation all
```

## References

- Z. Liu et al., "A ConvNet for the 2020s," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2022.
- "EuroSAT All Bands Dataset," Kaggle. [Online]. Available: https://www.kaggle.com/datasets/apollo2506/eurosat-dataset

