# Retrain Borzoi / FlashZoi

This repository contains code to **retrain, fine-tune, and analyze Borzoi / FlashZoi genomic models** using PyTorch Lightning.  
It supports large-scale training from **TFRecord datasets** as well as **bigWig-based pipelines**, with multi-species (human / mouse) and multi-task setups.

---

## Project Structure

```
arche-ai/
│
├── src/
│ └── myproject/
│ ├── datamodule_tfrecords.py
│ ├── finetune_model_lightning.py
│ ├── model.py
│ ├── loss.py
│ ├── utils.py
│ ├── train.py
│ └── utils.py
│
├── analyse_model_predictions/
│ ├── notebooks...
│
├── config/
│ ├── config.yaml
│ ├── data/
│ ├── model/
│ └── trainer/
│
├── pyproject.toml
├── uv.lock
└── README.md
```

---

## `src/myproject/`

This directory contains the **core training code**.

### Main components

- **DataModules**
  - `BorzoiDataModule`  
    Loads genomic data from **TFRecord shards** with optional:
    - distributed (DDP) sharding
    - buffering & prefetching
    - reverse-complement and shift augmentation
    - multi-species (human / mouse) alternating batches
  - `DataModule_bigWig`  
    Loads data directly from **bigWig signal tracks** for finetuning or analysis.

- **Models**
  - Borzoi / FlashZoi backbones
  - Head-adapter architectures for finetuning on new tasks
  - Multi-head (human + mouse) training support

- **Lightning Modules**
  - Training from scratch or finetuning
  - Progressive unfreezing of transformer layers
  - Masked losses (mappability / missing labels)
  - Per-family and per-track metrics

- **Losses**
  - Poisson–Multinomial loss for genomic count data
  - Mask-aware variants

- **Training Script**
  - Hydra-based configuration
  - Distributed training (DDP)
  - Checkpointing, early stopping, learning-rate scheduling
  - Weights & Biases logging

---

## `analyse_model_predictions/`

This directory is dedicated to **post-training analysis** of trained models.

Typical use cases:
- Inspect model predictions on genomic regions
- Compare predictions across checkpoints or training runs
- Visualize signal tracks and correlations
- Evaluate performance per assay, family, or species

This folder is intentionally separated from training code to keep
**experiments, notebooks, and analysis scripts isolated** from the core pipeline.

---

## Training

Training is launched via Hydra:

```
python src/myproject/train.py
```
All parameters (data paths, model configuration, training strategy) are defined in config/.

## Features

- TFRecord and bigWig pipelines
- Multi-species (human / mouse)
- Multi-task and family-based evaluation
- Large-scale distributed training (DDP)
- FlashAttention support
- Mask-aware losses for genomic data
- Clean separation between training and analysis

## Notes

- This repository is a custom retraining / experimentation framework built on top of **Borzoi / FlashZoi**.
- It is designed for research workflows on HPC clusters or multi-GPU systems.
- The code assumes familiarity with genomic deep learning and **PyTorch Lightning**.