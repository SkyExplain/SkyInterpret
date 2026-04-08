# 🔍 SkyInterpret

**A Python toolkit for interpretability and explainability of Neural Network classifications of CMB maps**

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19445676.svg)](https://doi.org/10.5281/zenodo.19445676)
[![arXiv](https://img.shields.io/badge/arXiv-2604.05290-red)](https://arxiv.org/abs/2604.05290)

---

## 📖 Overview

**SkyInterpret** is a Python package for performing **interpretability and explainability analyses** of Neural Network model selection on CMB maps. It builds directly on the classifications produced by [**SkyNeuralNets**](https://github.com/skyexplain/SkyNeuralNets), and provides tools to understand *what* the network has learned from CMB temperature and polarisation maps.

The core analysis relies on **SHAP (SHapley Additive exPlanations)** applied directly to the classified CMB images, with a key transformation step that reprojects SHAP attribution maps back onto the sphere as **HEALPix maps** — preserving the geometric structure of the CMB sky.

This code was developed as part of the analysis pipeline for [*Explaining Neural Networks on the Sky: Machine Learning Interpretability for CMB Maps*](https://arxiv.org/abs/XXXX.XXXXX).

---

## ✨ Features

- 🌐 **SHAP-to-HEALPix reprojection** — Converts Cartesian SHAP attribution maps (output of image-based explainers) back to full-sky HEALPix maps, for meaningful interpretation of feature importances on the sphere
- 🗺️ **Spherical coordinate mapping** — Handles the full astro-convention Cartesian projection, correctly mapping pixel coordinates of shap to spherical coordinates `(θ, φ)` via bilinear interpolation
- 🔎 **SHAP partition explainer** — Computes SHAP values using the `partition` algorithm with configurable maskers, number of evaluations (`max_evals`), and batch size
- 🎛️ **Flexible SHAP-explainer interface** — Supports different SHAP `Explainer` types, masking strategies (zero-masking, blur masking), and output labels for binary or multi-class model selection

---

## 📦 Installation

### Requirements

- Python ≥ 3.9
- numpy, scipy, matplotlib
- [healpy](https://healpy.readthedocs.io/)
- [shap](https://shap.readthedocs.io/)

All dependencies are listed in `requirements.txt`.

### Install

```bash
git clone https://github.com/skyexplain/SkyInterpret.git
cd SkyInterpret
pip install -e .
```

---

## 🚀 Quick Start

### 1. Compute SHAP values

```python
import shap

masker = shap.maskers.Image(mask_value=0, shape=X_train.shape)

explainer = shap.Explainer(
    f_logit,
    masker=masker,
    algorithm="partition",
    output_names=["feature"]
)

shap_values = explainer(X_to_explain, max_evals=30000, batch_size=32)
```

### 2. Reproject SHAP maps onto the sphere

```python
from skyinterpret import image_to_map

# shap_imgs: shape (N, H, W, 1)
healpix_shap = image_to_map(shap_imgs, nside=256)
# Output shape: (N, Npix, 1)
```

See **[Sandbox](https://github.com/skyexplain/Sandbox)** for examples.

---

## 🔗 Related Packages

This repository is part of a three-package ecosystem:

| Package | Description |
|---|---|
| [**SkySimulation**](https://github.com/skyexplain/SkySimulation) | CMB map simulation (T, Q, U) with ΛCDM and oscillatory features |
| [**SkyNeuralNets**](https://github.com/skyexplain/SkyNeuralNets) | NN-based model selection on CMB maps |
| [**SkyInterpret**](https://github.com/skyexplain/SkyInterpret) | Interpretability analysis of the trained neural networks *(this repo)* |

---

## 📄 Citation

If you use **SkyInterpret** in your research, please cite:

```bibtex
@article{ocampo2026explaining,
  author        = {Indira Ocampo and Guadalupe Cañas-Herrera},
  title         = {Explaining Neural Networks on the Sky: Machine Learning Interpretability for CMB Maps},
  year          = {2026},
  eprint        = {2604.05290},
  archivePrefix = {arXiv}
}
```

---

## 📬 Contact

For questions or issues, please open a [GitHub Issue](https://github.com/skyexplain/SkyInterpret/issues) or contact [indira.ocampo@csic.es](mailto:indira.ocampo@csic.es).
