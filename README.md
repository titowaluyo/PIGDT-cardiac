# PIGDT-Cardiac: Physics-Informed Generative Digital Twin for ECG Arrhythmia Detection

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official codebase for the paper:

> **"Physics-Informed Generative Digital Twin with Graph Neural Networks for Personalized Multi-Class ECG-Based Heart Disease Detection"**
> Tito Waluyo Purboyo — Universitas Telkom

---

## Overview

PIGDT is a five-class ECG arrhythmia classification framework combining:

| Component | Description |
|-----------|-------------|
| **PINN-Windkessel** | Physics-informed neural network solving a 3-element Windkessel ODE to derive patient-specific hemodynamic vectors |
| **hcDDPM** | Hemodynamically-conditioned Denoising Diffusion Probabilistic Model for realistic ECG synthesis |
| **58-dim Feature Extractor** | Time-domain, frequency, wavelet, TDA (topological), and graph spectral features |
| **GAT Classifier** | 3-layer Graph Attention Network with multi-head attention (K=8) |
| **MAML Personalization** | Model-Agnostic Meta-Learning enabling personalization from as few as 10 beats |

**Supported classes:** Normal (N), Atrial Fibrillation (AF), Ventricular Tachycardia (VT), Ischemia (ISC), Bundle Branch Block (BBB)

**Published results:** 97.5% accuracy · 97.3% macro-F1 on MIT-BIH + PTB-XL

---

## Repository Structure

```
PIGDT-cardiac/
├── src/
│   ├── config.py               # All hyperparameters (Table 1)
│   ├── utils.py                # Shared utilities, R-peak detection, metrics
│   ├── pinn_windkessel.py      # SIREN-PINN Windkessel solver (Algorithm A1)
│   ├── hcDDPM.py               # Hemodynamically-conditioned DDPM (Algorithm A2)
│   ├── feature_extraction.py   # 58-dimensional feature pipeline
│   ├── gat_maml.py             # GAT + MAML trainer (Algorithm A3)
│   ├── generate_dataset.py     # Synthetic ECG dataset generation
│   ├── train.py                # 3-stage training pipeline
│   ├── evaluate.py             # Evaluation, ablation, personalization
│   └── shap_analysis.py        # SHAP explainability & visualizations
├── data/                       # Place MIT-BIH / PTB-XL here
├── weights/                    # Saved model checkpoints
├── results/                    # Evaluation outputs
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone https://github.com/titowaluyo/PIGDT-cardiac
cd PIGDT-cardiac
pip install -r requirements.txt
```

**Python ≥ 3.9 required.** GPU strongly recommended (CUDA 11.8+).

---

## Data Preparation

### MIT-BIH Arrhythmia Database
```bash
pip install wfdb
python -c "import wfdb; wfdb.dl_database('mitdb', 'data/mitdb/')"
```
Source: https://physionet.org/content/mitdb/1.0.0/

### PTB-XL Database
Download from https://physionet.org/content/ptb-xl/1.0.3/ and extract to `data/ptbxl/`.

---

## Quick Start

### Full pipeline (train + evaluate)
```bash
python src/train.py --stage all --device cuda
```

### Individual stages
```bash
# Stage 1: Train PINN-Windkessel hemodynamic solver
python src/train.py --stage pinn

# Stage 2: Train hemodynamically-conditioned DDPM
python src/train.py --stage ddpm

# Stage 3: Pre-train GAT on synthetic data
python src/train.py --stage gat

# Stage 4: Fine-tune on real MIT-BIH + PTB-XL data
python src/train.py --stage finetune

# Stage 5: MAML meta-training for personalization
python src/train.py --stage maml
```

### Generate synthetic ECG dataset (1,200 signals, 5 classes)
```bash
python src/generate_dataset.py \
    --n 1200 \
    --out data/synthetic/ \
    --pinn-weights weights/pinn_best.pt \
    --ddpm-weights weights/ddpm_best.pt
```

### Evaluate
```bash
python src/evaluate.py \
    --data-dir data/ \
    --weights weights/gat_best.pt \
    --output results/
```

### SHAP analysis
```bash
python src/shap_analysis.py \
    --weights weights/gat_best.pt \
    --data-dir data/ \
    --output results/shap/
```

---

## Key Hyperparameters (Table 1)

| Parameter | Value |
|-----------|-------|
| PINN hidden layers | 6 × 256 (SIREN) |
| PINN training epochs | 25,000 |
| λ_PDE (physics loss weight) | 0.5 |
| N_c (collocation points) | 5,000 |
| DDPM timesteps T | 1,000 (cosine schedule) |
| Hemodynamic conditioning γ | 0.8 |
| Feature vector dimension | 58 |
| GAT layers | 3 |
| GAT attention heads K | 8 |
| GAT hidden dim | 128 |
| MAML inner LR α | 0.01 |
| MAML inner steps | 5 |
| Personalization shots | 10 beats |

---

## Supplementary Material

Complete algorithm pseudocodes, extended feature descriptions, and code availability notes are provided in **ESM_1.docx** (Online Resource 1).

---

## Citation

```bibtex
@article{purboyo2025pigdt,
  title   = {Physics-Informed Generative Digital Twin with Graph Neural Networks
             for Personalized Multi-Class ECG-Based Heart Disease Detection},
  author  = {Purboyo, Tito Waluyo},
  journal = {(under review)},
  year    = {2025},
  url     = {https://github.com/titowaluyo/PIGDT-cardiac}
}
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.

## Contact

Tito Waluyo Purboyo · Universitas Telkom · titowaluyo@telkomuniversity.ac.id
