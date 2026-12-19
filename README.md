# Mini DINO in PyTorch

## Installation

This project uses [uv](https://docs.astral.sh/uv/) to manage dependencies and run scripts.

Install the dependencies from the repository root:

```bash
uv sync
```

To install without development dependencies:

```bash
uv sync --no-dev
````

## About

Mini DINO is a PyTorch and Lightning implementation of **[DINO](https://arxiv.org/abs/2104.14294)** for
**CIFAR-10**. It compares two small Vision Transformers trained with self-supervision and from scratch.
The implementation draws on [FAIR's original DINO](https://github.com/facebookresearch/dino) and
[Gani et al.'s work on small-scale datasets](https://github.com/hananshafi/vits-for-small-scale-datasets).

The [student and teacher](src/mini_dino/models/dino.py) start with identical weights. The teacher sees two global
views of each image. The student sees those views and eight local crops. The [DINO loss](src/mini_dino/losses/dino.py)
trains the student to match the teacher's predictions across different views. After each optimizer step, the teacher
updates its weights with an exponential moving average of the student's weights.

| Backbone | Encoder blocks | Attention heads | Embedding dimension | MLP hidden dimension |
|----------|---------------:|----------------:|--------------------:|---------------------:|
| ViT-0.8M |              6 |               4 |                 128 |                  256 |
| ViT-2.8M |              9 |              12 |                 192 |                  384 |

Both [backbones](src/mini_dino/models/backbones/vit.py) use 4 × 4 patches. A 32 × 32 image gives 64 patch tokens
and one CLS token. For a 16 × 16 crop, the encoder interpolates the 8 × 8 grid of learned patch positions to 4 × 4
and keeps the separate CLS position. Classification uses the CLS token after the final LayerNorm.

The repository separates models, Lightning modules, transforms, losses and evaluation callbacks.
The training scripts use Pydantic configurations and log metrics to CSV and TensorBoard.

## Results

With **5,000 labels**, full fine-tuning reached **85.07%** on ViT-0.8M and **88.81%** on ViT-2.8M.
With **50,000 labels**, the highest accuracies were **93.25%** from scratch on ViT-0.8M and **95.78%**
on ViT-2.8M after DINO pretraining on all 50,000 images and full fine-tuning.

All runs use seed `42` and batch size `128`. Validation, checkpoint selection and final evaluation share the
official 10,000-image CIFAR-10 test split. This leaves no independent test set.

[Documentation artifacts](docs/README.md) include configurations, initialization logs, full metrics CSVs,
metric plots and animations of the learned representations.

### SSL pretraining

Each backbone was pretrained for **500 epochs** in two separate runs, one on **45,000 images** and one on **50,000 images**.
The 45k runs reserve 500 images per class for the 5k-label experiments. The 50k runs use the full training set.
The DINO objective uses no class labels.

| Backbone | SSL images | Best kNN accuracy | Last kNN accuracy | Best online linear accuracy | Last online linear accuracy |
|----------|-----------:|------------------:|------------------:|----------------------------:|----------------------------:|
| ViT-0.8M |     45,000 |        **80.48%** |            80.31% |                      82.43% |                      82.31% |
| ViT-0.8M |     50,000 |        **82.02%** |            81.92% |                      83.49% |                      83.35% |
| ViT-2.8M |     45,000 |        **86.48%** |            85.93% |                      87.53% |                      86.90% |
| ViT-2.8M |     50,000 |        **87.36%** |            86.92% |                      88.28% |                      87.84% |

Best values are independent maxima. Last values come from the end of the 500th epoch.
For each backbone and pretraining set, the checkpoint with the highest kNN accuracy supplies the
teacher encoder for linear probing and fine-tuning. Teacher epochs are zero-based. If several epochs
share the highest kNN accuracy, the earliest checkpoint is selected.

- **kNN** uses L2-normalized teacher CLS features from all 45,000 or 50,000 pretraining images as a labeled feature bank.
  The classifier votes with the 200 nearest neighbors at temperature `0.1`.
- **Online linear evaluation** trains a separate classifier on detached teacher CLS features from both global
  views using the pretraining images' labels. Its Adam optimizer uses LR `0.0001` and zero weight decay.
  Gradients update only this classifier. The linear probe below starts with a fresh head after pretraining.
- **SSL validation loss** uses ten randomly augmented views, a fixed teacher temperature of `0.07` and a frozen
  center. kNN, online accuracy evaluation and representation plots use deterministic evaluation transforms.

#### Pretraining settings

The [multi-crop transform](src/mini_dino/data/transforms/dino.py) samples two 32 × 32 global views
with crop scale `(0.7, 1.0)` and eight 16 × 16 local views with scale `(0.2, 0.5)`.
Each teacher view provides targets for the other nine student views, giving 18 cross-entropy terms per image.

| Setting | Both backbones |
|---|---|
| Student optimizer | AdamW with OneCycleLR, updated every step |
| Learning rate | 0.00004 → 0.001 over the first 5% of steps, then cosine decay to 0.00002 |
| Weight decay | Cosine increase from 0.01 to 0.1, with zero decay on biases and 1D parameters |
| Teacher EMA momentum | Cosine increase from 0.996 towards 1 |
| Student temperature | 0.1 |
| Teacher temperature | Linear warmup from 0.04 to 0.07 over 10 epochs, then 0.07 |
| Center momentum | 0.9 |
| Projection head | CLS → 512 → 512 → 256 → 1,024, with an L2-normalized bottleneck and weight-normalized output layer |
| Student output layer | Frozen for the first epoch |
| Regularization | No dropout. DropPath increases linearly from 0 to 0.1 across blocks in both encoders |

#### ViT-0.8M - 45k SSL images

[Config](docs/ssl/dino_vit-0.8m_cifar10_train45k_e-500/config.json) · [Initialization log](docs/ssl/dino_vit-0.8m_cifar10_train45k_e-500/logs.log) · [Metrics CSV](docs/ssl/dino_vit-0.8m_cifar10_train45k_e-500/metrics.csv) · [SSL loss](docs/ssl/dino_vit-0.8m_cifar10_train45k_e-500/loss.png) · [kNN accuracy](docs/ssl/dino_vit-0.8m_cifar10_train45k_e-500/knn_acc.png) · [Online accuracy](docs/ssl/dino_vit-0.8m_cifar10_train45k_e-500/online_acc.png) · [Encoder representations](docs/ssl/dino_vit-0.8m_cifar10_train45k_e-500/representations.gif)

| kNN accuracy                                                                                                                             | Online accuracy                                                                                                                               | Encoder representations                                                                                                                                  |
|------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------|
| ![Teacher kNN accuracy for ViT-0.8M pretrained on 45k images over 500 epochs](docs/ssl/dino_vit-0.8m_cifar10_train45k_e-500/knn_acc.png) | ![Online linear accuracy for ViT-0.8M pretrained on 45k images over 500 epochs](docs/ssl/dino_vit-0.8m_cifar10_train45k_e-500/online_acc.png) | ![UMAP of teacher features for ViT-0.8M pretrained on 45k images from epoch 1 to 500](docs/ssl/dino_vit-0.8m_cifar10_train45k_e-500/representations.gif) |

#### ViT-0.8M - 50k SSL images

[Config](docs/ssl/dino_vit-0.8m_cifar10_train50k_e-500/config.json) · [Initialization log](docs/ssl/dino_vit-0.8m_cifar10_train50k_e-500/logs.log) · [Metrics CSV](docs/ssl/dino_vit-0.8m_cifar10_train50k_e-500/metrics.csv) · [SSL loss](docs/ssl/dino_vit-0.8m_cifar10_train50k_e-500/loss.png) · [kNN accuracy](docs/ssl/dino_vit-0.8m_cifar10_train50k_e-500/knn_acc.png) · [Online accuracy](docs/ssl/dino_vit-0.8m_cifar10_train50k_e-500/online_acc.png) · [Encoder representations](docs/ssl/dino_vit-0.8m_cifar10_train50k_e-500/representations.gif)

| kNN accuracy                                                                                                                             | Online accuracy                                                                                                                               | Encoder representations                                                                                                                                  |
|------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------|
| ![Teacher kNN accuracy for ViT-0.8M pretrained on 50k images over 500 epochs](docs/ssl/dino_vit-0.8m_cifar10_train50k_e-500/knn_acc.png) | ![Online linear accuracy for ViT-0.8M pretrained on 50k images over 500 epochs](docs/ssl/dino_vit-0.8m_cifar10_train50k_e-500/online_acc.png) | ![UMAP of teacher features for ViT-0.8M pretrained on 50k images from epoch 1 to 500](docs/ssl/dino_vit-0.8m_cifar10_train50k_e-500/representations.gif) |

#### ViT-2.8M - 45k SSL images

[Config](docs/ssl/dino_vit-2.8m_cifar10_train45k_e-500/config.json) · [Initialization log](docs/ssl/dino_vit-2.8m_cifar10_train45k_e-500/logs.log) · [Metrics CSV](docs/ssl/dino_vit-2.8m_cifar10_train45k_e-500/metrics.csv) · [SSL loss](docs/ssl/dino_vit-2.8m_cifar10_train45k_e-500/loss.png) · [kNN accuracy](docs/ssl/dino_vit-2.8m_cifar10_train45k_e-500/knn_acc.png) · [Online accuracy](docs/ssl/dino_vit-2.8m_cifar10_train45k_e-500/online_acc.png) · [Encoder representations](docs/ssl/dino_vit-2.8m_cifar10_train45k_e-500/representations.gif)

| kNN accuracy                                                                                                                             | Online accuracy                                                                                                                               | Encoder representations                                                                                                                                  |
|------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------|
| ![Teacher kNN accuracy for ViT-2.8M pretrained on 45k images over 500 epochs](docs/ssl/dino_vit-2.8m_cifar10_train45k_e-500/knn_acc.png) | ![Online linear accuracy for ViT-2.8M pretrained on 45k images over 500 epochs](docs/ssl/dino_vit-2.8m_cifar10_train45k_e-500/online_acc.png) | ![UMAP of teacher features for ViT-2.8M pretrained on 45k images from epoch 1 to 500](docs/ssl/dino_vit-2.8m_cifar10_train45k_e-500/representations.gif) |

#### ViT-2.8M - 50k SSL images

[Config](docs/ssl/dino_vit-2.8m_cifar10_train50k_e-500/config.json) · [Initialization log](docs/ssl/dino_vit-2.8m_cifar10_train50k_e-500/logs.log) · [Metrics CSV](docs/ssl/dino_vit-2.8m_cifar10_train50k_e-500/metrics.csv) · [SSL loss](docs/ssl/dino_vit-2.8m_cifar10_train50k_e-500/loss.png) · [kNN accuracy](docs/ssl/dino_vit-2.8m_cifar10_train50k_e-500/knn_acc.png) · [Online accuracy](docs/ssl/dino_vit-2.8m_cifar10_train50k_e-500/online_acc.png) · [Encoder representations](docs/ssl/dino_vit-2.8m_cifar10_train50k_e-500/representations.gif)

| kNN accuracy                                                                                                                             | Online accuracy                                                                                                                               | Encoder representations                                                                                                                                  |
|------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------|
| ![Teacher kNN accuracy for ViT-2.8M pretrained on 50k images over 500 epochs](docs/ssl/dino_vit-2.8m_cifar10_train50k_e-500/knn_acc.png) | ![Online linear accuracy for ViT-2.8M pretrained on 50k images over 500 epochs](docs/ssl/dino_vit-2.8m_cifar10_train50k_e-500/online_acc.png) | ![UMAP of teacher features for ViT-2.8M pretrained on 50k images from epoch 1 to 500](docs/ssl/dino_vit-2.8m_cifar10_train50k_e-500/representations.gif) |

The animations follow the same 10,000 evaluation images over completed epochs **1–500**, sampled more densely
at the start. Class labels determine the colors. UMAP fits a new projection at each epoch using only the features,
so a cluster can rotate or move between frames even when its members stay together.

### Supervised training and fine-tuning

The **5k** runs use the 5,000 images reserved before pretraining on 45k images. The **45k** supervised runs
use the same images as the 45k DINO runs. The **50k** runs use the entire training set. For teachers
pretrained on all 50,000 images, linear probing and fine-tuning used only the full 50k labeled set.

Each run uses a single linear classification layer on the final CLS features.

- **Supervised from scratch** trains the encoder and classifier from random initialization.
- **Linear probing** freezes the pretrained teacher encoder in evaluation mode and trains a new classifier.
- **Full fine-tuning** updates the pretrained teacher encoder and the new classifier together.

Each percentage links to the run's metrics CSV and reports `test_acc` for the checkpoint with the highest
`val_acc`. Bold marks the highest accuracy in each column separately for supervised training from scratch
and for linear probing and fine-tuning after DINO pretraining. **AugMix** includes CutMix or MixUp at the batch level.

#### ViT-0.8M classification comparison

|     Training     |   Augmentation   |                                                                                            5k labels |                                                                                            45k labels |                                                                                            50k labels |
|:----------------:|:----------------:|-----------------------------------------------------------------------------------------------------:|------------------------------------------------------------------------------------------------------:|------------------------------------------------------------------------------------------------------:|
|    Supervised    |     Standard     |                        [59.62%](docs/supervised/vit-0.8m_cifar10_standard_train5k_e-500/metrics.csv) |                        [84.49%](docs/supervised/vit-0.8m_cifar10_standard_train45k_e-500/metrics.csv) |                        [85.14%](docs/supervised/vit-0.8m_cifar10_standard_train50k_e-500/metrics.csv) |
|    Supervised    |      AugMix      |                      **[70.93%](docs/supervised/vit-0.8m_cifar10_augmix_train5k_e-500/metrics.csv)** |                      **[92.58%](docs/supervised/vit-0.8m_cifar10_augmix_train45k_e-500/metrics.csv)** |                      **[93.25%](docs/supervised/vit-0.8m_cifar10_augmix_train50k_e-500/metrics.csv)** |
|   **Training**   | **Augmentation** |                                                                              **5k labels (SSL 45k)** |                                                                              **50k labels (SSL 45k)** |                                                                              **50k labels (SSL 50k)** |
|   Linear probe   |     Standard     | [80.86%](docs/finetuning/dino_vit-0.8m_ssl45k_linear-probe_adamw_standard_train5k_e-100/metrics.csv) | [81.87%](docs/finetuning/dino_vit-0.8m_ssl45k_linear-probe_adamw_standard_train50k_e-100/metrics.csv) | [82.53%](docs/finetuning/dino_vit-0.8m_ssl50k_linear-probe_adamw_standard_train50k_e-100/metrics.csv) |
| Full fine-tuning |     Standard     |   [83.35%](docs/finetuning/dino_vit-0.8m_ssl45k_finetuning_adamw_standard_train5k_e-100/metrics.csv) |   [92.37%](docs/finetuning/dino_vit-0.8m_ssl45k_finetuning_adamw_standard_train50k_e-100/metrics.csv) |   [92.28%](docs/finetuning/dino_vit-0.8m_ssl50k_finetuning_adamw_standard_train50k_e-100/metrics.csv) |
| Full fine-tuning |      AugMix      | **[85.07%](docs/finetuning/dino_vit-0.8m_ssl45k_finetuning_adamw_augmix_train5k_e-100/metrics.csv)** | **[92.98%](docs/finetuning/dino_vit-0.8m_ssl45k_finetuning_adamw_augmix_train50k_e-100/metrics.csv)** | **[93.03%](docs/finetuning/dino_vit-0.8m_ssl50k_finetuning_adamw_augmix_train50k_e-100/metrics.csv)** |

#### ViT-2.8M classification comparison

|     Training     |   Augmentation   |                                                                                            5k labels |                                                                                            45k labels |                                                                                            50k labels |
|:----------------:|:----------------:|-----------------------------------------------------------------------------------------------------:|------------------------------------------------------------------------------------------------------:|------------------------------------------------------------------------------------------------------:|
|    Supervised    |     Standard     |                        [59.27%](docs/supervised/vit-2.8m_cifar10_standard_train5k_e-500/metrics.csv) |                        [85.96%](docs/supervised/vit-2.8m_cifar10_standard_train45k_e-500/metrics.csv) |                        [87.15%](docs/supervised/vit-2.8m_cifar10_standard_train50k_e-500/metrics.csv) |
|    Supervised    |      AugMix      |                      **[70.49%](docs/supervised/vit-2.8m_cifar10_augmix_train5k_e-500/metrics.csv)** |                      **[94.84%](docs/supervised/vit-2.8m_cifar10_augmix_train45k_e-500/metrics.csv)** |                      **[95.28%](docs/supervised/vit-2.8m_cifar10_augmix_train50k_e-500/metrics.csv)** |
|   **Training**   | **Augmentation** |                                                                           **5k labels (SSL 45k)** |                                                                           **50k labels (SSL 45k)** |                                                                           **50k labels (SSL 50k)** |
|   Linear probe   |     Standard     | [84.44%](docs/finetuning/dino_vit-2.8m_ssl45k_linear-probe_adamw_standard_train5k_e-100/metrics.csv) | [86.83%](docs/finetuning/dino_vit-2.8m_ssl45k_linear-probe_adamw_standard_train50k_e-100/metrics.csv) | [87.35%](docs/finetuning/dino_vit-2.8m_ssl50k_linear-probe_adamw_standard_train50k_e-100/metrics.csv) |
| Full fine-tuning |     Standard     |   [86.98%](docs/finetuning/dino_vit-2.8m_ssl45k_finetuning_adamw_standard_train5k_e-100/metrics.csv) |   [93.41%](docs/finetuning/dino_vit-2.8m_ssl45k_finetuning_adamw_standard_train50k_e-100/metrics.csv) |   [93.92%](docs/finetuning/dino_vit-2.8m_ssl50k_finetuning_adamw_standard_train50k_e-100/metrics.csv) |
| Full fine-tuning |      AugMix      | **[88.81%](docs/finetuning/dino_vit-2.8m_ssl45k_finetuning_adamw_augmix_train5k_e-100/metrics.csv)** | **[95.74%](docs/finetuning/dino_vit-2.8m_ssl45k_finetuning_adamw_augmix_train50k_e-100/metrics.csv)** | **[95.78%](docs/finetuning/dino_vit-2.8m_ssl50k_finetuning_adamw_augmix_train50k_e-100/metrics.csv)** |

With AdamW and AugMix, full fine-tuning improved on training from scratch by **14.14 percentage points**
for ViT-0.8M and **18.32 points** for ViT-2.8M on 5k labels.

With 50k labels and the same augmentations, ViT-0.8M fine-tuning underperformed training from scratch by
**0.27 points** after SSL on 45k images and **0.22 points** after SSL on 50k images. ViT-2.8M fine-tuning
outperformed training from scratch by **0.46** and **0.50 points**, respectively.

Each comparison uses one seed. The fine-tuned models trained for 500 epochs of DINO followed by
100 epochs with labels. The supervised models trained for 500 epochs with labels.

#### Classification settings

| Setting      | Supervised from scratch | Linear probe     | Full fine-tuning |
|--------------|-------------------------|------------------|------------------|
| Epochs       | 500                     | 100              | 100              |
| Optimizer    | AdamW                   | AdamW            | AdamW            |
| Encoder LR   | 0.001 peak              | Frozen           | 0.001 initial    |
| Head LR      | 0.001 peak              | 0.1 initial      | 0.1 initial      |
| LR schedule  | OneCycleLR per step     | Cosine per epoch | Cosine per epoch |
| Weight decay | 0.01 → 0.1              | 0                | 0                |

Training from scratch uses the same learning rate and weight decay schedules as SSL pretraining.
[Linear probing and full fine-tuning](src/mini_dino/modules/supervised_classifier.py) use AdamW with `CosineAnnealingLR`.
The learning rate updates once per epoch and decays to zero over 100 epochs without warmup
(`T_max=100`, `eta_min=0`).
All classification runs use cross-entropy with label smoothing `0.1`.

- **Standard** uses a random 32 × 32 crop with 4 pixels of padding, a horizontal flip with probability 0.5
  and CIFAR-10 normalization.
- **AugMix** applies severity 3 after the same crop and flip, before normalization. Each batch then uses either CutMix
  (`alpha=1.0`) or MixUp (`alpha=0.8`) with equal probability.
- **Evaluation** converts images to floats in [0, 1] and applies CIFAR-10 normalization without random transforms.

#### ViT-2.8M fine-tuning on 50k labels

With AdamW and AugMix, ViT-2.8M reached **95.74%** after pretraining on 45k images and **95.78%** after
pretraining on 50k images. The plots show training and validation over all 100 fine-tuning epochs.

**SSL on 45k images (95.74%)**

[Config](docs/finetuning/dino_vit-2.8m_ssl45k_finetuning_adamw_augmix_train50k_e-100/config.json) · [Initialization log](docs/finetuning/dino_vit-2.8m_ssl45k_finetuning_adamw_augmix_train50k_e-100/logs.log) · [Metrics CSV](docs/finetuning/dino_vit-2.8m_ssl45k_finetuning_adamw_augmix_train50k_e-100/metrics.csv) · [Accuracy](docs/finetuning/dino_vit-2.8m_ssl45k_finetuning_adamw_augmix_train50k_e-100/acc.png) · [Loss](docs/finetuning/dino_vit-2.8m_ssl45k_finetuning_adamw_augmix_train50k_e-100/loss.png)

| Accuracy                                                                                                                                                                               | Loss                                                                                                                                                                                         |
|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| ![Training and validation accuracy for ViT-2.8M fine-tuned on 50k labels after SSL on 45k images](docs/finetuning/dino_vit-2.8m_ssl45k_finetuning_adamw_augmix_train50k_e-100/acc.png) | ![Training and validation cross-entropy for ViT-2.8M fine-tuned on 50k labels after SSL on 45k images](docs/finetuning/dino_vit-2.8m_ssl45k_finetuning_adamw_augmix_train50k_e-100/loss.png) |

**SSL on 50k images (95.78%)**

[Config](docs/finetuning/dino_vit-2.8m_ssl50k_finetuning_adamw_augmix_train50k_e-100/config.json) · [Initialization log](docs/finetuning/dino_vit-2.8m_ssl50k_finetuning_adamw_augmix_train50k_e-100/logs.log) · [Metrics CSV](docs/finetuning/dino_vit-2.8m_ssl50k_finetuning_adamw_augmix_train50k_e-100/metrics.csv) · [Accuracy](docs/finetuning/dino_vit-2.8m_ssl50k_finetuning_adamw_augmix_train50k_e-100/acc.png) · [Loss](docs/finetuning/dino_vit-2.8m_ssl50k_finetuning_adamw_augmix_train50k_e-100/loss.png)

| Accuracy                                                                                                                                                                               | Loss                                                                                                                                                                                         |
|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| ![Training and validation accuracy for ViT-2.8M fine-tuned on 50k labels after SSL on 50k images](docs/finetuning/dino_vit-2.8m_ssl50k_finetuning_adamw_augmix_train50k_e-100/acc.png) | ![Training and validation cross-entropy for ViT-2.8M fine-tuned on 50k labels after SSL on 50k images](docs/finetuning/dino_vit-2.8m_ssl50k_finetuning_adamw_augmix_train50k_e-100/loss.png) |

The [artifact index](docs/README.md#classification) links to the configs, logs, CSVs and plots for all 30 classification runs.

## Usage

Scripts are executed from the repository root. Experiment settings are configured directly in each script
using the [Pydantic configuration models](src/mini_dino/config/models.py).

### Training

```bash
# SSL pretraining
uv run python scripts/training/train_dino.py

# Supervised training
uv run python scripts/training/train_supervised_classifier.py

# Linear probing and full fine-tuning
uv run python scripts/training/train_finetuning.py
```

### Run outputs and examples

CIFAR-10 is downloaded automatically into `datasets/`. Each training script creates a timestamped directory under
`runs/` containing:

- `config.json` and `logs.log` - configuration, model details and training logs.
- `csv/metrics.csv` - step and epoch metrics.
- `tensorboard/` - TensorBoard event files.
- `metrics_plots/` - metric curves updated after each completed epoch.
- `checkpoints/` - best and last training states.
- `representation_plots/` - epoch PNGs when the representation callback is enabled.

Additional examples are available in:

- [scripts/data/](scripts/data/) - datasets, dataloaders and multi-crop augmentation visualizations.
- [scripts/models/](scripts/models/) - model creation and summaries.
- [scripts/losses/](scripts/losses/) - DINO loss examples and comparison with Lightly.
- [scripts/modules/](scripts/modules/) - DINO Lightning module creation and a single training step.

## Development

### Dependencies

Install the development dependencies:

```bash
uv sync --group dev
```

Or install a specific dependency group defined in `pyproject.toml`:

```bash
uv sync --group <GROUP_NAME>
```

Add a project dependency:

```bash
uv add <PACKAGE_NAME>
```

Add a development dependency:

```bash
uv add --group dev <PACKAGE_NAME>
```

### Versioning

Set the project version:

```bash
uv version <VERSION>
```

Or increment a version component:

```bash
uv version --bump <SEMVER_PART> # e.g. major, minor, patch
```

### Pre-commit

This project uses pre-commit to ensure that the code is formatted correctly.

Install the Git hooks:

```bash
uv run pre-commit install
```

Run pre-commit on all files:

```bash
uv run pre-commit run --all-files
```
