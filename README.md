# Few-Shot Adaptation of Foundation Models (TPA-17)

Evaluation and comparison of fine-tuning and parameter-efficient adaptation
strategies for image classification with very few labels per class. The code
trains and evaluates two image-only foundation models:

- **ViT-B/16** (`google/vit-base-patch16-224`, supervised ImageNet pretraining)
- **DINOv3-B/16** (`vit_base_patch16_dinov3.lvd1689m`, self-supervised DINOv3)

on two datasets:

- **Flowers102** — 102 classes, 5 training images per class
- **Oxford-IIIT Pet** — 37 classes, 10 training images per class

Five adaptation strategies are compared: full fine-tuning, linear probing
(LP), LoRA, BitFit, and a training-free nearest-class-mean (NCM) classifier.

Headline result: in this low-label regime the frozen representation matters
more than the number of trainable parameters. NCM is the most accurate method
on all four dataset/backbone combinations (98.44–99.71% on Flowers102 and
91.48–93.69% on Pet) while training nothing. Full DINOv3 fine-tuning overfits
the ten-shot Pet training set (46.59%).

---

## Table of contents

1. [Repository layout](#repository-layout)
2. [Environment setup](#environment-setup)
3. [Data preparation](#data-preparation)
4. [Quick start: reproduce all results](#quick-start-reproduce-all-results)
5. [Command-line reference](#command-line-reference)
6. [Adaptation methods](#adaptation-methods)
7. [Configuration defaults](#configuration-defaults)
8. [Outputs and artifacts](#outputs-and-artifacts)
9. [Inference and qualitative checks](#inference-and-qualitative-checks)
10. [Analysis, report, and presentation](#analysis-report-and-presentation)
11. [Reproducibility notes and caveats](#reproducibility-notes-and-caveats)
12. [Troubleshooting](#troubleshooting)

---

## Repository layout

```
CV_TPA/
├── src/
│   ├── vit/                 # ViT-B/16 pipeline (dataset, model, train, evaluate, report)
│   └── dino_v3/             # DINOv3-B/16 pipeline (same structure + predict CLI)
├── data/                    # Datasets (gitignored)
├── results/                 # Per-run metrics and analysis (gitignored)
├── logs/                    # Lightning logs and checkpoints (gitignored)
├── test_folder/             # Hand-selected images for qualitative checks
├── archs/                   # Architecture diagrams (ViT, DINOv3)
├── docs/                    # Reference papers (TPA brief, LoRA, BitFit, Grad-CAM)
├── TPA_Report/              # IEEE LaTeX report and figure/table generators
├── TPA_Presentation/        # Beamer deck and figure generator
├── classifier.py            # Reusable inference helper for both pipelines
├── build_analysis.py        # Cross-pipeline comparison tables and trade-off plots
├── run_vit.sh               # Run the full ViT sweep on both datasets
├── run_dino.sh              # Run the full DINOv3 sweep on both datasets
├── test.ipynb               # Notebook with qualitative prediction examples
└── requirements.txt
```

Each pipeline is a Python package with a CLI:

- `python -m src.vit.main ...`
- `python -m src.dino_v3.main ...`

---

## Environment setup

The experiments were run with Python 3.10+ and PyTorch on an NVIDIA RTX PRO
4000 Blackwell GPU (24 GB). A CPU works for smoke tests and inference but is
very slow for training.

```bash
# 1. Create/activate a conda environment (the run scripts default to "torch_env")
conda create -n torch_env python=3.11 -y
conda activate torch_env

# 2. Install dependencies
pip install -r requirements.txt

# 3. Extra packages used by dataset loaders and figure scripts
pip install scipy pillow
```

`run_vit.sh` and `run_dino.sh` look for a conda environment named `torch_env`.
Override it if yours is different:

```bash
CONDA_ENV=my_env bash run_vit.sh
```

Notes:

- `scipy` is required to read the Flowers102 `.mat` metadata and by the figure
  generators. It is not listed in `requirements.txt`, so install it explicitly.
- A Hugging Face token is optional. Set `HF_TOKEN` if you hit rate limits when
  downloading the ViT image processor or DINOv3 weights:
  `export HF_TOKEN=...`.

---

## Data preparation

`data/`, `results*`, and `logs/` are gitignored. The repository expects the
following layout (all paths are created or downloaded by the code where noted):

```
data/
├── flowers-102/
│   ├── jpg/                 # 8189 images: image_00001.jpg ... image_08189.jpg
│   ├── imagelabels.mat
│   ├── setid.mat
│   ├── train/<class>/*.jpg  # 1020 images (10 per class)
│   ├── val/<class>/*.jpg    # 1020 images (10 per class)
│   └── test/<class>/*.jpg   # 6149 images
└── oxford_pet/
    ├── train/<breed>/*.jpg  # 3680 images, 37 breeds
    └── test/<breed>/*.jpg   # 3669 images, 37 breeds
```

### Flowers102

The **DINOv3 pipeline** loads Flowers102 through
`torchvision.datasets.Flowers102(download=True)`, so `jpg/`,
`imagelabels.mat`, and `setid.mat` are downloaded and extracted automatically
on first use.

The **ViT pipeline** loads the `train/`, `val/`, and `test/` ImageFolder
directories, which must exist. Create them from the official split IDs with:

```python
import re
from pathlib import Path

import scipy.io as sio
from torchvision.datasets import Flowers102

root = Path("data/flowers-102")
setids = sio.loadmat(root / "setid.mat", squeeze_me=True)
labels = sio.loadmat(root / "imagelabels.mat", squeeze_me=True)["labels"]
id_to_label = {i: int(label) - 1 for i, label in enumerate(labels, start=1)}

def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower().replace("?", "")).strip("_")

class_names = [slug(name) for name in Flowers102.classes]
splits = {"train": "trnid", "val": "valid", "test": "tstid"}

for split, key in splits.items():
    for image_id in setids[key].tolist():
        target_dir = root / split / class_names[id_to_label[image_id]]
        target_dir.mkdir(parents=True, exist_ok=True)
        src = root / "jpg" / f"image_{image_id:05d}.jpg"
        dst = target_dir / src.name
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(Path("../..") / "jpg" / src.name)
```

This creates 102 class folders per split (1020 / 1020 / 6149 images). The
loader remaps ImageFolder's alphabetical class order back to the canonical
Flowers102 label order, so existing checkpoints and `classifier.py` class names
remain valid.

### Oxford-IIIT Pet

The Pet dataset is **not downloaded automatically**. Download it from the
official Oxford source ([https://www.robots.ox.ac.uk/~vgg/data/pets/](https://www.robots.ox.ac.uk/~vgg/data/pets/)) and
arrange the images into one folder per breed:

- training images from `annotations/trainval.txt` → `data/oxford_pet/train/<breed>/`
- test images from `annotations/test.txt` → `data/oxford_pet/test/<breed>/`

Breed folder names are lowercase with underscores, e.g. `abyssinian`,
`american_bulldog`, `german_shorthaired`. There is no validation folder:
`--val-fraction` (default `0.2`) of each breed's test images is held out
deterministically for validation, and the remainder forms the test split.

---

## Quick start: reproduce all results

Run from the repository root after the environment and data are ready.

```bash
# ViT-B/16: all 5 methods on Flowers102 + Oxford-IIIT Pet, 20 epochs, batch 32
bash run_vit.sh

# DINOv3-B/16: all 5 methods on both datasets, 20 epochs, batch 32
bash run_dino.sh
```

Both scripts:

- use 5 shots/class for Flowers102 and 10 shots/class for Oxford-IIIT Pet,
- train with seed 42, 20 epochs, batch size 32,
- write results to `results/<family>/<dataset>/<method>/seed_42/`,
- call `build_analysis.py` at the end to write comparison tables and plots.

Expected runtime depends on the GPU; full fine-tuning is the slowest method
(roughly 250–480 s per run on the reference RTX PRO 4000). NCM needs only a
single forward pass (about 7–13 s).

### Quick smoke test (no long training)

```bash
python -m src.vit.main sweep --methods lp ncm --shots-per-class 2 --epochs 1 \
    --limit-batches 2 --max-eval-batches 3 --grad-cam-samples 2

python -m src.dino_v3.main sweep --methods lp ncm --shots-per-class 2 --epochs 1 \
    --limit-batches 2 --max-eval-batches 3 --grad-cam-samples 2
```

---

## Command-line reference

### ViT pipeline — `python -m src.vit.main`

Subcommands: `train`, `evaluate`, `sweep`, `report`.

```bash
# Train one method and evaluate it on val/test
python -m src.vit.main train \
    --method lora --dataset flowers102 --shots-per-class 5 \
    --epochs 20 --batch-size 32 --seed 42

# Sweep several methods sequentially, then write the comparison report
python -m src.vit.main sweep \
    --methods full lp lora bitfit ncm --dataset flowers102 \
    --shots-per-class 5 --epochs 20 --batch-size 32 --skip-existing

# Re-evaluate an existing checkpoint
python -m src.vit.main evaluate \
    --checkpoint logs/vit/flowers102/vit_classifier_lora/version_0/checkpoints/best.ckpt \
    --dataset flowers102

# Rebuild tables/plots from all existing metrics
python -m src.vit.main report
```

`--skip-existing` reuses runs whose `metrics.json` already exists.

### DINOv3 pipeline — `python -m src.dino_v3.main`

Subcommands: `train`, `evaluate`, `predict`, `sweep`, `report`.

```bash
# Train one method
python -m src.dino_v3.main train \
    --method lora --dataset oxfordiiitpet --shots-per-class 10 \
    --epochs 20 --batch-size 32

# Sweep and report
python -m src.dino_v3.main sweep \
    --methods full lp lora bitfit ncm --dataset oxfordiiitpet \
    --shots-per-class 10 --val-fraction 0.2 --epochs 20 --batch-size 32

# Evaluate a checkpoint
python -m src.dino_v3.main evaluate \
    --checkpoint logs/dino_v3/flowers102/dinov3_classifier_lora/version_0/checkpoints/best.ckpt \
    --dataset flowers102

# Inference from a checkpoint
python -m src.dino_v3.main predict \
    --checkpoint logs/dino_v3/flowers102/dinov3_classifier_lora/version_0/checkpoints/best.ckpt \
    --images data/flowers-102/jpg/image_00001.jpg --top-k 5

# Inference from NCM prototypes
python -m src.dino_v3.main predict \
    --prototypes results/dino_v3/flowers102/ncm/seed_42/prototypes.npz \
    --image-dir test_folder/flowers102 --output predictions.csv

# Rebuild tables/plots
python -m src.dino_v3.main report
```

### Common flags

| Flag                                               | Meaning                                                                                                            |
| -------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `--dataset`                                      | `flowers102` or `oxfordiiitpet` (aliases: `flowers`, `pets`, `oxford-pets`, `oxford_iiit_pet`)         |
| `--method`                                       | `full`, `lp`, `lora`, `bitfit`, `ncm` (aliases: `peft`→`lora`, `zs`→`ncm`, `linear`→`lp`) |
| `--shots-per-class`                              | Training images per class; omit or `0` for the full split                                                        |
| `--val-fraction`                                 | Fraction of each Pet test class held out for validation (default 0.2)                                              |
| `--epochs`                                       | Maximum training epochs (default 30; scripts use 20)                                                               |
| `--patience`                                     | Early-stopping patience on validation loss (default 10)                                                            |
| `--batch-size`                                   | Batch size (default 16; scripts use 32)                                                                            |
| `--num-workers`                                  | DataLoader workers                                                                                                 |
| `--lr`, `--weight-decay`                       | Optimizer hyperparameters                                                                                          |
| `--lora-r`, `--lora-alpha`, `--lora-dropout` | LoRA configuration                                                                                                 |
| `--seed`                                         | Random seed (default 42)                                                                                           |
| `--data-root`                                    | Dataset root (default `data`)                                                                                    |
| `--results-dir`                                  | Output directory for run artifacts                                                                                 |
| `--log-dir`                                      | Lightning log/checkpoint directory                                                                                 |
| `--tsne-samples`, `--grad-cam-samples`         | Diagnostic sample counts                                                                                           |
| `--max-eval-batches`, `--limit-batches`        | Smoke-test caps (0 / 1.0 = no cap)                                                                                 |

---

## Adaptation methods

| Method     | Trainable parameters | Description                                           |
| ---------- | -------------------- | ----------------------------------------------------- |
| `full`   | 100%                 | All backbone and head weights                         |
| `lp`     | 0.03–0.09%          | Frozen backbone; linear classifier head only          |
| `lora`   | 0.7–1.1%            | Low-rank adapters on attention projections + head     |
| `bitfit` | 0.12–0.21%          | All backbone bias terms + head                        |
| `ncm`    | 0                    | Training-free class prototypes on frozen CLS features |

LoRA uses `r=16`, `alpha=32`, dropout `0.1`. Target modules are `q_proj`/`v_proj`
for the Hugging Face ViT and `attn.qkv`/`attn.proj` for the `timm` DINOv3.

NCM computes one cosine-similarity prototype per class from the labeled shots
and classifies by nearest prototype. It needs no optimizer and no gradients.
Neither backbone is a vision-language model, so text-prompt zero-shot is not
available; NCM is the training-free baseline.

---

## Configuration defaults

| Setting                          | ViT (`src/vit`)               | DINOv3 (`src/dino_v3`)             |
| -------------------------------- | ------------------------------- | ------------------------------------ |
| Model                            | `google/vit-base-patch16-224` | `vit_base_patch16_dinov3.lvd1689m` |
| Dataset                          | `flowers102`                  | `flowers102`                       |
| Shots per class                  | full split                      | full split                           |
| Epochs                           | 30                              | 30                                   |
| Batch size                       | 16                              | 16                                   |
| Learning rate                    | 1e-4                            | 1e-4                                 |
| Weight decay                     | 0.05                            | 0.05                                 |
| Early-stopping patience          | 10                              | 10                                   |
| Seed                             | 42                              | 42                                   |
| LoRA `r` / `alpha` / dropout | 16 / 32 / 0.1                   | 16 / 32 / 0.1                        |
| Default log dir                  | `src/vit/logs`                | `src/dino_v3/logs`                 |
| Default results dir              | `results/vit`                 | `results/dino_v3`                  |

The run scripts override epochs to 20, batch size to 32, shots to 5 (Flowers)
or 10 (Pet), and log dirs to `logs/vit` / `logs/dino_v3`.

---

## Outputs and artifacts

Each run writes to `results/<family>/<dataset>/<method>/seed_<seed>/`:

- `metrics.json` — top-1/top-5 accuracy, macro and weighted F1, validation
  metrics, trainable/total parameters, trainable fraction, training time,
  peak GPU memory, best validation loss, checkpoint path, notes
- `predictions.npz` — validation/test logits, labels, and CLS embeddings
- `per_class_f1.csv` — per-class F1 scores
- `confusion_matrix.csv` — test confusion matrix
- `figures/confusion_test.png`
- `figures/tsne_val.png`
- `figures/gradcam_val.png`
- `prototypes.npz` — class prototypes and metadata (NCM runs only)

Sweep/report outputs:

- `results/analysis/<dataset>/<family>/summary.csv`
- `results/analysis/<dataset>/<family>/summary.md`
- `results/analysis/<dataset>/<family>/tradeoffs.png`
- `results/analysis/<dataset>/<family>/accuracy_pareto.png`

Checkpoints are written by PyTorch Lightning under the log directory:

```
logs/<family>/<dataset>/<family>_classifier_<method>/version_<n>/checkpoints/best.ckpt
```

For example:

```
logs/vit/flowers102/vit_classifier_lora/version_0/checkpoints/best.ckpt
logs/dino_v3/oxfordiiitpet/dinov3_classifier_full/version_0/checkpoints/best.ckpt
```

NCM runs have no checkpoint; use `prototypes.npz` instead.

---

## Inference and qualitative checks

`classifier.py` is a standalone helper for both pipelines. It resolves a
checkpoint/run directory/prototypes file and returns the top-k classes.

```python
from classifier import classify_image

results = classify_image(
    model_name="logs/dino_v3/flowers102/dinov3_classifier_lora/version_0/checkpoints/best.ckpt",
    dataset="flowers102",
    image_path="test_folder/flowers102/test_1_1.jpeg",
    method="lora",
    top_k=5,
)

for item in results:
    print(item["rank"], item["class_name"], item["confidence"])
```

NCM inference from saved prototypes:

```python
results = classify_image(
    model_name="results/dino_v3/flowers102/ncm/seed_42/prototypes.npz",
    dataset="flowers102",
    image_path="test_folder/flowers102/test_1_1.jpeg",
    method="ncm",
    top_k=5,
)
```

See `test.ipynb` for a full loop over `test_folder/` and all methods.

The DINOv3 CLI also supports batch inference directly (see the `predict`
examples above). Writing `--output predictions.csv` or `--output predictions.json` saves the results.

---

## Analysis, report, and presentation

### Cross-pipeline analysis

```bash
python build_analysis.py
```

Reads every `metrics.json` under `results/vit` and `results/dino_v3` and writes
the grouped summary tables and trade-off plots under `results/analysis/`.

### Figures

```bash
# Figures and LaTeX tables for the report (also builds the deck figures)
python TPA_Report/make_report_figures.py

# Figures for the Beamer deck
python TPA_Presentation/make_deck_figures.py
```

Both scripts read from `results/` and `data/`; they do not train models. The
report generator imports the deck generator, so run it from the repository
root.

### Report (IEEE LaTeX)

```bash
cd TPA_Report
latexmk -pdf CV_TPA_report.tex
```

Output: `TPA_Report/CV_TPA_report.pdf`.

### Presentation (Beamer)

```bash
cd TPA_Presentation
latexmk -pdf main.tex
```

Output: `TPA_Presentation/main.pdf`.

---

## Reproducibility notes and caveats

- **Seeds:** all runs use `seed=42`. Lightning seeds Python/NumPy/PyTorch and
  the DataLoader workers.
- **Few-shot subset:** the training subset is chosen deterministically per
  class using `torch.randperm` with the seed. Two seeds give different subsets.
- **Flowers102 class order:** the ViT ImageFolder loader remaps folders
  (alphabetical) to the canonical Flowers102 label order, matching the DINOv3
  pipeline and `classifier.py`. Folder contents within a class are ordered
  alphabetically by ImageFolder, whereas `torchvision`'s split uses
  `setid.mat` order, so the exact few-shot images can differ from a
  torchvision-only run even with the same seed. Aggregate results are
  unaffected in expectation, but numbers are not bit-identical.
- **Validation:** Flowers102 uses its official validation split (1020 images).
  Oxford-IIIT Pet derives validation as `--val-fraction` (default 20%) of each
  breed's test images; the flag has no effect on Flowers102.
- **NCM:** prototypes are built from the labeled training shots only, so NCM is
  a true few-shot baseline with zero trainable parameters.
- **Hardware:** peak-memory and timing numbers depend on the GPU and software
  versions. The reported runs used an NVIDIA RTX PRO 4000 Blackwell (24 GB).
- **Determinism:** GPU kernels and DataLoader worker scheduling can introduce
  small non-determinism even with a fixed seed.

---

## Troubleshooting

**`ModuleNotFoundError: torchvision` / `transformers` / `timm`**

Activate the right environment and install dependencies:

```bash
conda activate torch_env
pip install -r requirements.txt
```

**`FileNotFoundError: data/flowers-102/train` (ViT pipeline)**

The ViT loader needs the ImageFolder splits. Run the Flowers102 preparation
snippet in [Data preparation](#data-preparation). The DINOv3 pipeline does not
need these folders (it uses `torchvision.datasets.Flowers102`).

**`FileNotFoundError: data/oxford_pet/train`**

Download Oxford-IIIT Pet and arrange it as `data/oxford_pet/{train,test}/<breed>/`
as described in [Data preparation](#data-preparation).

**CUDA out of memory**

Reduce `--batch-size` (e.g. 16 or 8), or lower `--grad-cam-samples` and
`--tsne-samples`. Full fine-tuning uses the most memory.

**Hugging Face rate-limit warning**

Set a token: `export HF_TOKEN=...`.

**`No metrics.json files found under results/...`**

Run a sweep first (or point `--results-dir` at an existing results tree), then
rerun `build_analysis.py` / the report subcommand.

**`latexmk: command not found`**

Install a TeX distribution (e.g. TeX Live) or compile with `pdflatex` manually.

---

## References

- Dosovitskiy et al., *An Image is Worth 16×16 Words*, ICLR 2021
- Siméoni et al., *DINOv3*, arXiv 2025
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022
- Ben Zaken et al., *BitFit*, ACL 2022
- Selvaraju et al., *Grad-CAM*, ICCV 2017
- van der Maaten & Hinton, *Visualizing Data using t-SNE*, JMLR 2008
- Nilsback & Zisserman, *Automated Flower Classification over a Large Number of Classes*, ICVGIP 2008
- Parkhi et al., *Cats and Dogs*, CVPR 2012

## Acknowledgements

Pretrained ViT and DINOv3 checkpoints were obtained from Google/Hugging Face
and Meta/`timm`, respectively. Experiments were run on an NVIDIA RTX PRO 4000
Blackwell GPU. The implementation uses PyTorch, PyTorch Lightning, Hugging Face
Transformers, PEFT, `timm`, scikit-learn, and torchvision. AI-assisted
boilerplate code generation and documentation used DeepSeek-V4-Flash (AITool).
