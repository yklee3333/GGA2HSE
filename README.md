# GGA2HSE

This repository implements a machine learning model introduced in the study  
**“Data-driven design of semiconductor-microbe biohybrids for C5 photosynthesis from CO₂.”**

The model is designed to map band gaps calculated at the generalized gradient approximation (GGA) level to predictions that approximate hybrid-functional (HSE) band gaps. By learning the relationship between GGA and HSE calculations from a computational materials database, the model enables efficient estimation of higher-fidelity electronic properties without performing computationally expensive hybrid-functional calculations.

The implementation largely follows the original **Mat2Spec-based architecture**, with minor modifications introduced for this project. The model is trained using a published database of semiconducting inorganic materials and is intended for accelerated materials screening workflows.

---

# Model Source

The core model architecture in this repository is derived from:

**Mat2Spec**  
https://github.com/gomes-lab/Mat2Spec

The original implementation is distributed under the **MIT License**.

This repository contains modified portions of the original code.  
Changes include minor architectural adjustments and project-specific modifications.

Proper attribution to the original authors is provided in accordance with the MIT license.

---

# Dataset

The dataset used in this project originates from the following publication:

Kim, S., Lee, M., Hong, C., et al.  
**A band-gap database for semiconducting inorganic materials calculated with hybrid functional.**  
Scientific Data 7, 387 (2020).  
https://doi.org/10.1038/s41597-020-00723-8

The article is distributed under the **Creative Commons Attribution 4.0 International License (CC BY 4.0)**, and the associated metadata are released under the **Creative Commons CC0 Public Domain Dedication**.

Users of this repository should cite the original dataset publication if the dataset is used in subsequent research.


---

# Requirements

- Python 3.10
- PyTorch 1.11.0 (CUDA 11.3)
- PyTorch Geometric 2.4.0 (torch-scatter 2.0.9, torch-sparse 0.6.13)
- pymatgen 2023.12.18, scikit-learn 1.3.2, pandas 2.1.4, numpy 1.26.3, tqdm, tabulate

---

# Installation

```bash
conda create -n gga2hse python=3.10 -y
conda activate gga2hse
pip install torch==1.11.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
pip install torch-scatter==2.0.9 torch-sparse==0.6.13 -f https://data.pyg.org/whl/torch-1.11.0+cu113.html
pip install torch-geometric==2.4.0 pymatgen==2023.12.18 scikit-learn==1.3.2 pandas==2.1.4 numpy==1.26.3 tqdm==4.66.1 tabulate==0.9.0
```

---

# Usage

1. Unzip `processed_SNUMAT.zip`.
2. Run `train.py`.

```bash
unzip processed_SNUMAT.zip
python train.py
```

---

# License

The source code in this repository is distributed under the **MIT License**, consistent with the license of the original Mat2Spec implementation.

The dataset referenced in this repository originates from Kim et al. (Scientific Data, 2020) and is distributed under the **Creative Commons Attribution 4.0 International License (CC BY 4.0)**, with associated metadata released under **CC0**.

Users of this repository should cite the original publications if the code or dataset is used in subsequent research.
