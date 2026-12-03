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

The atom feature file `SNUMAT_POSCAR/atom_init.json` is taken from **CGCNN** (https://github.com/txie-93/cgcnn; T. Xie and J. C. Grossman, *Phys. Rev. Lett.* 120, 145301 (2018)).

---

# Dataset

The dataset used in this project originates from the following publication:

Kim, S., Lee, M., Hong, C., et al.  
**A band-gap database for semiconducting inorganic materials calculated with hybrid functional.**  
Scientific Data 7, 387 (2020).  
https://doi.org/10.1038/s41597-020-00723-8

The article is distributed under the **Creative Commons Attribution 4.0 International License (CC BY 4.0)**, and the associated metadata are released under the **Creative Commons CC0 Public Domain Dedication**.

Users of this repository should cite the original dataset publication if the dataset is used in subsequent research.

## Materials Project data (prediction set)

The prediction set consists of 80,975 non-metallic materials from the **Materials Project**: their crystal structures (`nonmetaldatabase.zip`, one POSCAR file per Materials Project ID) and their GGA band gaps (`nonmetal_bandgap_data.csv`).

Materials Project data are made available under the **Creative Commons Attribution 4.0 International License (CC BY 4.0)**. If you use these data, please cite the Materials Project:

- M. K. Horton et al., “Accelerated data-driven materials science with the Materials Project,” *Nature Materials* 24, 1522–1532 (2025). https://doi.org/10.1038/s41563-025-02272-0
- A. Jain et al., “Commentary: The Materials Project: A materials genome approach to accelerating materials innovation,” *APL Materials* 1, 011002 (2013). https://doi.org/10.1063/1.4812323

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

# Data

Large data files are attached to the [latest release](https://github.com/yklee3333/GGA2HSE/releases/latest):

- `processed_SNUMAT.zip`: pre-processed crystal graphs of all SNUMAT structures (training, validation and test sets), used by `train.py` and `evaluate.py` (extracts to `processed_SNUMAT/`).
- `nonmetaldatabase.zip`: POSCAR files of the Materials Project prediction set, used by `predict.py` (extracts to `nonmetaldatabase/`).

Files included in this repository:

- `PANDAS.csv`: SNUMAT entries with columns `ID`, `GGA`, `HSE` and `gap` (= HSE − GGA), in eV. The model is trained to predict `gap`.
- `nonmetal_bandgap_data.csv`: Materials Project IDs and GGA band gaps (eV) of the prediction set, with columns `ID` and `GGA`.
- `SNUMAT_POSCAR/atom_init.json`: atom feature vectors (see **Model Source**).

```bash
wget https://github.com/yklee3333/GGA2HSE/releases/latest/download/processed_SNUMAT.zip
wget https://github.com/yklee3333/GGA2HSE/releases/latest/download/nonmetaldatabase.zip
```

---

# Usage

## 1. Training

1. Download `processed_SNUMAT.zip` (see **Data**).
2. Unzip `processed_SNUMAT.zip`.
3. Run `train.py`.

```bash
unzip processed_SNUMAT.zip
mkdir -p TRAINED
python train.py
```

The data are split into training, validation and test sets (80/10/10, random seed 1). The checkpoint with the lowest validation error is saved to `TRAINED/model_Mat2Spec_TRIAL_repeat_re___trainsize0.5.chkpt`.

## 2. Prediction for the Materials Project prediction set

1. Download `nonmetaldatabase.zip` (see **Data**) and unzip it.
2. Copy `atom_init.json` into the structure folder.
3. Run `predict.py` with a trained checkpoint.

```bash
unzip nonmetaldatabase.zip
cp SNUMAT_POSCAR/atom_init.json nonmetaldatabase/
python predict.py --poscar-dir nonmetaldatabase --out nonmetal_prediction.csv --workers 8
```

- `--ckpt`: checkpoint to use (default: the checkpoint written by `train.py`).
- `--workers`: number of CPU processes that build crystal graphs from the POSCAR files, which is the slowest step. Set it to the number of available CPU cores.
- A GPU is used automatically when available.

The predictions are written to `nonmetal_prediction.csv`:

- `ID`: Materials Project ID
- `GGA`: GGA band gap (eV)
- `gap`: predicted Δ = HSE − GGA (eV)
- `pred`: predicted HSE band gap = GGA + Δ (eV)

### Reproducibility note

Retrained models are not bit-identical because of random initialization and GPU non-determinism. In our tests, the Δ predictions of independently trained models on the prediction set agreed with a median absolute difference of about 0.1 eV (Pearson r ≈ 0.85).

## 3. Held-out test evaluation

```bash
python evaluate.py
```

`evaluate.py` rebuilds the same training/validation/test split as `train.py` (80/10/10, random seed 1) and evaluates a checkpoint on the test set, which is used neither for training nor for model selection. It reports MAE, RMSE and R² for Δ and for the HSE band gap (GGA + Δ), and writes per-material predictions to `test_predictions.csv`.

- `--ckpt`: checkpoint to evaluate (default: the checkpoint written by `train.py`).
- `--split val`: evaluate the validation set instead.

As in `predict.py`, predictions are made without latent sampling. The validation error that `train.py` prints during training is computed with latent sampling and in standardized units, so it can differ from the values reported by `evaluate.py`.

---

# License

The source code in this repository is distributed under the **MIT License**, consistent with the license of the original Mat2Spec implementation.

The dataset referenced in this repository originates from Kim et al. (Scientific Data, 2020) and is distributed under the **Creative Commons Attribution 4.0 International License (CC BY 4.0)**, with associated metadata released under **CC0**.

The Materials Project data (`nonmetaldatabase.zip`, `nonmetal_bandgap_data.csv`) are distributed under the **Creative Commons Attribution 4.0 International License (CC BY 4.0)**.

Users of this repository should cite the original publications if the code or dataset is used in subsequent research.
