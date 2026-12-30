# GL-INP: Global-to-Local Intrinsic Normal Prototypes with Shared-Weight Mixture-of-Experts for Multi-Class Industrial Anomaly Detection

This repository contains the official PyTorch implementation of our research paper **GL-INP**, extending [INP-Former](https://arxiv.org/abs/2503.02424) for unified multi-class unsupervised industrial anomaly detection.

## Abstract

Unsupervised industrial anomaly detection identifies defective products and localizes anomalous regions using only defect-free training images. INP-Former achieves strong memory-free performance by extracting Intrinsic Normal Prototypes (INPs) directly from each test image to guide feature reconstruction. However, uniform averaging of intermediate encoder features limits depth-specific processing, while single-stage global prototype extraction can blur fine-grained 2D spatial structures. We propose **GL-INP**, an enhanced INP-Former integrating a *shared-weight multi-layer Mixture-of-Experts (MoE)* with *two-stage global-to-local prototype extraction*. A compact sparse MoE shared across intermediate frozen DINOv2 layers enables token-wise specialization while reducing MoE parameters by 87.5% relative to per-layer MoEs. Six global prototypes first capture image-wide normal context, while an MTDL-adapted multi-head grouped convolutional branch strengthens 2D local neighborhoods; an independent local extractor then refines the prototypes to guide the INP-Guided Decoder. Under unified multi-class evaluation, GL-INP improves pixel localization on MVTec-AD (98.5% P-AUROC, 67.8% P-F1-max, 95.0% P-AUPRO) and VisA (+1.9% P-AP to 48.1%, +1.1% P-F1-max to 51.8%, +0.4% mAD to 84.0%), while remaining competitive in pixel ranking on Real-IAD (99.1% P-AUROC, 94.7% P-AUPRO).

## Main Contributions

1. **Shared-Weight Multi-Layer Sparse MoE**
   - Applies a single lightweight sparse top-2 MoE (4 experts, no auxiliary balancing loss) shared across intermediate frozen DINOv2 layers (`2–9`).
   - Enables emergent shallow-to-deep specialization while reducing MoE parameters by **87.5%** compared with layer-specific MoEs.

2. **Two-Stage Global-to-Local Prototype Extraction with MTDL**
   - Extracts 6 global prototypes from fused MoE features to anchor image-wide normal semantics.
   - Enhances 2D patch-grid neighborhood structure via a depth-1, 12-head grouped convolutional branch adapted from MTDL (`TransConv2d`), followed by an independent local extractor that refines the global prototypes before guiding the INP-Guided Decoder.

![Overview of GL-INP](assets/fig2_architecture.png)

## Experimental Results

### Datasets
- **MVTec-AD**: 15 categories (5 textures, 10 objects), 3,629 train / 1,725 test images.
- **VisA**: 12 object categories, 8,659 train / 2,162 test images.
- **Real-IAD**: 30 multi-view object categories (standard single-view split).

### Hardware
- GPU: Google Colab G4 (NVIDIA RTX PRO 6000 Blackwell, 96 GB)

### Main Results (%)

| Dataset | Method | I-AUROC | I-AP | I-F1-max | P-AUROC | P-AP | P-F1-max | P-AUPRO | **mAD** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MVTec-AD** | INP-Former (reproduced) | **99.7** | **99.9** | **99.2** | 98.4 | **67.5** | 67.5 | 94.8 | **89.6** |
| | **GL-INP (Ours)** | **99.7** | **99.9** | **99.2** | **98.5** | 67.3 | **67.8** | **95.0** | **89.6** |
| **VisA** | INP-Former (reproduced) | **98.9** | **99.0** | **96.3** | **99.0** | 46.2 | 50.7 | **95.2** | 83.6 |
| | **GL-INP (Ours)** | **98.9** | **99.0** | **96.3** | **99.0** | **48.1** | **51.8** | 95.1 | **84.0** |
| **Real-IAD** | INP-Former (reproduced) | **90.5** | **88.1** | **81.5** | **99.1** | **44.2** | **47.9** | **95.1** | **78.1** |
| | **GL-INP (Ours)** | 90.2 | 87.6 | 80.9 | **99.1** | 42.1 | 46.2 | 94.7 | 77.3 |

![Qualitative Comparison](assets/fig3_qualitative.png)

## Requirements

### Hardware
- GPU: Google Colab G4 (NVIDIA RTX PRO 6000 Blackwell, 96 GB)

### Software
- Python 3.13
- PyTorch 2.11+ with CUDA
- Install dependencies:
```bash
git clone https://github.com/KhoiNguyen0000/GL-INP.git
cd GL-INP
pip install -r requirements.txt
```

## Usage

### Training

- **MVTec-AD**
```bash
python main.py --dataset MVTec-AD --data_path /path/to/MVTec-AD \
  --local_type MTDL --mtdl_depth 1 --optimizer_profile adamw-linear \
  --lr 3e-4 --weight_decay 1e-4 --batch_size 16 --total_epochs 300 \
  --loss_weight 0.2 --gamma 4 --seed 1 \
  --inp_extractor_init_std 0.01 --decoder_proj_init_std 0.01
```

- **VisA**
```bash
python main.py --dataset VisA --data_path /path/to/VisA \
  --local_type MTDL --mtdl_depth 1 --optimizer_profile adamw-linear \
  --lr 3e-4 --weight_decay 1e-4 --batch_size 16 --total_epochs 300 \
  --loss_weight 0.2 --gamma 3 --seed 1 \
  --inp_extractor_init_std 0.01 --decoder_proj_init_std 0.01
```

- **Real-IAD**
```bash
python main.py --dataset Real-IAD --data_path /path/to/Real-IAD \
  --local_type MTDL --mtdl_depth 1 --optimizer_profile adamw-linear \
  --lr 5e-4 --weight_decay 1e-4 --batch_size 32 --total_epochs 300 \
  --loss_weight 0.2 --gamma 4 --seed 1 \
  --inp_extractor_init_std 0.02 --decoder_proj_init_std 0.02
```

### Testing
```bash
python main.py --phase test --dataset MVTec-AD --data_path /path/to/MVTec-AD \
  --local_type MTDL --mtdl_depth 1 --checkpoint_path /path/to/model.pth
```

*(Optional ablation flags: add `--no_moe` to disable Shared MoE, or `--no_local` to disable MTDL + Stage-2 Local Extractor.)*

## Authors

- Nguyen Tan Khoi Nguyen (nguyennguyentankhoi@gmail.com)
- Huynh Cong Viet Ngu\* (nguhcv@fe.edu.vn)

FPT University, Ho Chi Minh Campus, Vietnam  
\* Corresponding author
