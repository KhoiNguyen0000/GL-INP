# GL-INP: Global-to-Local Intrinsic Normal Prototypes with Shared-Weight Mixture-of-Experts for Multi-Class Industrial Anomaly Detection

[![Python](https://img.shields.io/badge/Python-3.13-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C.svg?logo=pytorch)](https://pytorch.org/)
[![Backbone](https://img.shields.io/badge/Backbone-DINOv2--R%20ViT--B%2F14-blue)](#overview)
[![Benchmarks](https://img.shields.io/badge/Benchmarks-MVTec--AD%20%7C%20VisA%20%7C%20Real--IAD-green)](#main-results)

**Official PyTorch implementation of *GL-INP***  
**Authors:** Nguyen Tan Khoi Nguyen, Huynh Cong Viet Ngu\*  
**Affiliation:** FPT University, Ho Chi Minh Campus, Vietnam  
**Contact:** `nguyennguyentankhoi@gmail.com`, `nguhcv@fe.edu.vn`

---

## Overview

**GL-INP** extends [INP-Former](https://arxiv.org/abs/2503.02424) for **unified multi-class unsupervised industrial anomaly detection** while preserving memory-free inference, the six-prototype decoder interface, and standard reconstruction/coherence objectives.

To overcome uniform multi-layer feature averaging and single-stage global prototype extraction in INP-Former, GL-INP introduces two targeted architectural upgrades:

1. **Shared-Weight Multi-Layer Sparse MoE (`models/MixtureOfExperts.py`)**: Shares a single lightweight linear router and $N_E=4$ two-layer GELU MLP experts (top-$2$ routing, no auxiliary balancing loss) across intermediate frozen DINOv2 layers $\{2\text{--}9\}$, enabling emergent shallow-to-deep specialization while reducing MoE parameters by **87.5%** relative to per-layer MoEs.
2. **Two-Stage Global-to-Local Prototype Extraction with MTDL (`models/MTDL.py`, `models/inp_former.py`)**: Extracts $M=6$ global prototypes to anchor image-wide normal context, enhances 2D patch-grid neighborhood interactions via a depth-$1$, $12$-head grouped convolutional branch adapted from MTDL (`TransConv2d`), and refines the prototypes with an independent local aggregation block before guiding the INP-Guided Decoder.

<p align="center">
  <img src="assets/fig2_architecture.png" alt="GL-INP Architecture" width="100%">
</p>

---

## Main Results

Unified multi-class unsupervised anomaly detection and localization results (%) evaluated under the exact same pipeline (`300` epochs, frozen `dinov2reg_vit_base_14`, $M=6$ prototypes):

| Dataset | Method | I-AUROC | I-AP | I-F1-max | P-AUROC | P-AP | P-F1-max | P-AUPRO | **mAD** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MVTec-AD** | Dinomaly | 99.6 | 99.8 | 99.1 | 98.3 | 65.6 | 66.9 | 94.4 | 89.1 |
| *(15 classes)* | INP-Former (reproduced) | **99.7** | **99.9** | **99.2** | 98.4 | **67.5** | 67.5 | 94.8 | **89.6** |
| | **GL-INP (Ours)** | **99.7** | **99.9** | **99.2** | **98.5** | 67.3 | **67.8** | **95.0** | **89.6** |
| **VisA** | Dinomaly | 98.7 | 98.8 | 95.9 | 98.7 | **48.6** | **52.3** | 95.1 | **84.0** |
| *(12 classes)* | INP-Former (reproduced) | **98.9** | **99.0** | **96.3** | **99.0** | 46.2 | 50.7 | **95.2** | 83.6 |
| | **GL-INP (Ours)** | **98.9** | **99.0** | **96.3** | **99.0** | **48.1** *(+1.9)* | **51.8** *(+1.1)* | 95.1 | **84.0** *(+0.4)* |
| **Real-IAD** | Dinomaly | 89.4 | 86.8 | 80.2 | 99.0 | 39.8 | 44.9 | 93.9 | 76.3 |
| *(30 classes)* | INP-Former (reproduced) | **90.5** | **88.1** | **81.5** | **99.1** | **44.2** | **47.9** | **95.1** | **78.1** |
| | **GL-INP (Ours)** | 90.2 | 87.6 | 80.9 | **99.1** | 42.1 | 46.2 | 94.7 | 77.3 |

### Qualitative Comparison

<p align="center">
  <img src="assets/fig3_qualitative.png" alt="Qualitative Comparison" width="100%">
</p>

---

## Installation

```bash
git clone https://github.com/KhoiNguyen0000/GL-INP.git
cd GL-INP

# Create a virtual environment (tested on Python 3.13; PyTorch 2.11 supports up to Python 3.14)
conda create -n gl-inp python=3.13 -y
conda activate gl-inp

# Install dependencies
pip install -r requirements.txt
```

> **Note:** Pretrained `dinov2reg_vit_base_14` weights are automatically downloaded and cached under `backbones/weights/` on first run. If you only run the paper's MTDL branch (`--local_type MTDL`), `natten` is not required.

---

## Dataset Preparation

Download and organize the benchmarks into the following directory layouts:

- **MVTec-AD** & **VisA** (PyTorch/MVTec folder format):
```text
/path/to/MVTec-AD/   (or /path/to/VisA/)
├── <category>/
│   ├── train/good/
│   ├── test/
│   │   ├── good/
│   │   └── <defect_type>/
│   └── ground_truth/<defect_type>/
```

- **Real-IAD** (standard single-view JSON split):
```text
/path/to/Real-IAD/
├── realiad_1024/
│   └── <category>/...
└── realiad_jsons/
    └── realiad_jsons/
        └── <category>.json
```

---

## Training & Evaluation

### 1. Unified Multi-Class Training (Exact Paper Configurations)

- **MVTec-AD** (`batch_size=16`, `lr=3e-4`, `gamma=4`, `init_std=0.01`, no augmentation):
```bash
python main.py \
  --dataset MVTec-AD \
  --data_path /path/to/MVTec-AD \
  --local_type MTDL --mtdl_depth 1 \
  --optimizer_profile adamw-linear --lr 3e-4 --weight_decay 1e-4 \
  --batch_size 16 --total_epochs 300 --loss_weight 0.2 --gamma 4 --seed 1 \
  --inp_extractor_init_std 0.01 --decoder_proj_init_std 0.01
```

- **VisA** (`batch_size=16`, `lr=3e-4`, `gamma=3`, `init_std=0.01`, no augmentation):
```bash
python main.py \
  --dataset VisA \
  --data_path /path/to/VisA \
  --local_type MTDL --mtdl_depth 1 \
  --optimizer_profile adamw-linear --lr 3e-4 --weight_decay 1e-4 \
  --batch_size 16 --total_epochs 300 --loss_weight 0.2 --gamma 3 --seed 1 \
  --inp_extractor_init_std 0.01 --decoder_proj_init_std 0.01
```

- **Real-IAD** (`batch_size=32`, `lr=5e-4`, `gamma=4`, `init_std=0.02`, no augmentation):
```bash
python main.py \
  --dataset Real-IAD \
  --data_path /path/to/Real-IAD \
  --local_type MTDL --mtdl_depth 1 \
  --optimizer_profile adamw-linear --lr 5e-4 --weight_decay 1e-4 \
  --batch_size 32 --total_epochs 300 --loss_weight 0.2 --gamma 4 --seed 1 \
  --inp_extractor_init_std 0.02 --decoder_proj_init_std 0.02
```

### 2. Evaluation (Testing a Trained Checkpoint)

```bash
python main.py \
  --phase test \
  --dataset MVTec-AD \
  --data_path /path/to/MVTec-AD \
  --local_type MTDL --mtdl_depth 1 \
  --checkpoint_path /path/to/model.pth
```

### 3. Component Ablation Flags

`main.py` natively supports disabling each proposed component individually:
- **Without Shared MoE** (reverts to uniform layer averaging): add `--no_moe`
- **Without MTDL + Stage-2 Local Extractor** (reverts to single-stage global INP extraction): add `--no_local`

---

## Repository Structure

```text
GL-INP/
├── main.py                      # Unified multi-class training, evaluation & ablation entry point
├── models/
│   ├── inp_former.py            # GL-INP pipeline (Shared MoE + Global-to-Local MTDL + Decoder + Coherence Loss)
│   ├── MixtureOfExperts.py      # Shared-weight sparse top-k MoE module
│   ├── MTDL.py                  # TransConv2d / MTDLLocalBlock (2D grouped conv + grouped FFN + BN)
│   ├── vision_transformer.py    # Global/Local Aggregation_Block & Prototype_Attention decoder blocks
│   └── vit_encoder.py           # Frozen DINOv2-R backbone loader
├── utils/
│   ├── Soft_mining_loss.py      # Soft Mining reconstruction loss
│   └── evaluate.py              # Image- & pixel-level evaluation metrics (AUROC, AP, F1-max, AUPRO)
├── data/                        # Dataset loaders for MVTec-AD, VisA, and Real-IAD
├── assets/                      # Architecture and qualitative comparison figures
└── requirements.txt
```

---

## Acknowledgements

This repository builds upon [INP-Former](https://arxiv.org/abs/2503.02424), [Dinomaly](https://github.com/guojiajeremy/Dinomaly), [MTDL](https://arxiv.org/abs/2503.00175), and [DINOv2](https://github.com/facebookresearch/dinov2). We thank the authors for releasing their open-source implementations.

---

## Citation

If you find this repository helpful for your research, please consider citing:

```bibtex
@inproceedings{nguyen2026glinp,
  title     = {GL-INP: Global-to-Local Intrinsic Normal Prototypes with Shared-Weight Mixture-of-Experts for Multi-Class Industrial Anomaly Detection},
  author    = {Nguyen, Nguyen Tan Khoi and Ngu, Huynh Cong Viet},
  booktitle = {Proceedings of ...},
  year      = {2026}
}
```
