# Network Intrusion Detection: PCA+SVM vs. Deep Learning on NSL-KDD

**CSCI 459 — AI Enhanced Security | Texas A&M University**  
**Author:** Brad Treece  
**Instructor:** Dr. Ahmet Kurt | Spring 2025

## Overview

This project compares classical machine learning (PCA + SVM) against deep learning (PyTorch MLP) for network intrusion detection on the NSL-KDD dataset. It also explores quantum machine learning (QSVC and VQC) using IBM Quantum hardware.

**Key results (binary classification):**
- SVM: 77.6% accuracy, F1 = 0.761
- MLP: 79.9% accuracy, F1 = 0.791

## Project Structure

```
├── data/
│   ├── raw/                  # NSL-KDD raw dataset files
│   └── processed/            # Preprocessed numpy arrays
├── figures/                   # All generated plots
├── models/                    # Trained model artifacts (.pkl, .pt, .json)
├── notebooks/
│   ├── 01_eda.ipynb          # Exploratory data analysis
│   ├── 02_preprocessing.ipynb # Data preprocessing pipeline
│   ├── 03_classical_ml.ipynb  # PCA + SVM with GridSearchCV
│   ├── 04_deep_learning.ipynb # PyTorch MLP classifier
│   ├── 05_evaluation.ipynb    # Model comparison and evaluation
│   ├── 06_presentation.ipynb  # Presentation figures
│   ├── 07_quantum_ml.ipynb    # Quantum SVM (QSVC) via IBM Quantum
│   └── 08_quantum_vqc.ipynb   # Variational Quantum Classifier
├── src/
│   └── preprocessing.py       # Reusable preprocessing module
├── tests/                     # Unit and property-based tests
├── NIDS_Presentation.pptx     # Final presentation slides
└── README.md
```

## Setup Instructions

### 1. Create virtual environment

```bash
python -m venv .venv
```

### 2. Activate the environment

**Windows (PowerShell):**
```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS/Linux:**
```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install numpy pandas scikit-learn matplotlib seaborn joblib jupyter
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

For quantum notebooks (optional):
```bash
pip install qiskit qiskit-ibm-runtime qiskit-machine-learning qiskit-algorithms python-dotenv
```

### 4. Run the notebooks in order

```
01_eda.ipynb              → Exploratory analysis and visualizations
02_preprocessing.ipynb    → Generates data/processed/*.npy files
03_classical_ml.ipynb     → Trains PCA+SVM models
04_deep_learning.ipynb    → Trains PyTorch MLP models
05_evaluation.ipynb       → Compares all models, generates comparison figures
06_presentation.ipynb     → Generates presentation-specific figures
07_quantum_ml.ipynb       → Quantum SVM (requires IBM Quantum token)
08_quantum_vqc.ipynb      → Variational Quantum Classifier (requires IBM Quantum token)
```

**Note:** Notebook 02 must be run before 03–08, as it generates the preprocessed data files.

### 5. Run tests (optional)

```bash
pip install pytest hypothesis
pytest tests/ -v
```

## Quantum Notebooks (Optional)

Notebooks 07 and 08 require an IBM Quantum account:

1. Sign up at [quantum.ibm.com](https://quantum.ibm.com)
2. Create a `.env` file in the project root:
   ```
   IBM_QUANTUM_TOKEN=your_token_here
   ```
3. The notebooks will load the token automatically via `python-dotenv`

## Dataset

**NSL-KDD** — an improved version of KDD Cup '99 for network intrusion detection evaluation.

- 125,973 training records, 22,544 test records
- 41 features per record
- 5 classes: Normal, DoS, Probe, R2L, U2R
- Source: [University of New Brunswick](https://www.unb.ca/cic/datasets/nsl.html)

## Models

| Model | Binary Accuracy | Binary F1 | 5-Class F1 (weighted) |
|-------|----------------|-----------|----------------------|
| Dummy baseline | 43.1% | 0.000 | — |
| PCA + SVM (RBF) | 77.6% | 0.761 | 0.694 |
| PyTorch MLP | 79.9% | 0.791 | 0.746 |

## Technologies

- Python 3.11+
- scikit-learn (SVM, PCA, GridSearchCV)
- PyTorch (MLP classifier)
- Qiskit (Quantum SVM, VQC)
- IBM Quantum (Heron R2 processor — ibm_fez)
- matplotlib, seaborn (visualization)
