# AI<sup>2</sup>EMD: Artificial Intelligence *ab initio* Electrolyte Molecular Dynamics

AI<sup>2</sup>EMD is a unified framework that provides a high-precision machine learning force field (MLFF) simulation pipeline for liquid electrolytes. This repository hosts the source code for the hierarchical active learning workflow and the dynamic ensemble selection algorithm, enabling efficient and accurate molecular simulations for electrolyte materials.

---

## 📦 Pretrained Models

After six iterations of hierarchical active learning, we provide the trained AI<sup>2</sup>EMD sub-models, which are ready for inference and downstream tasks:

| Folder | Description |
| :--- | :--- |
| `BaseModels/` | Full-precision (double-precision) base models from the six active learning iterations, suitable for high-accuracy computational tasks. |
| `BaseModels_float32/` | Single-precision (float32) versions of the base models, offering significantly faster inference speeds with virtually no loss in accuracy. Recommended for large-scale batch simulations. |
| `finetuned_model/` | Fine-tuned models specifically for SEI (Solid Electrolyte Interphase) reaction simulations, built upon the base models for specialized battery research applications. |

---

## 🚀 Getting Started

To get started with AI<sup>2</sup>EMD, please ensure that your environment meets the following requirements:

### Prerequisites

- `Deepmd-kit >= 3.0.1`
- `LAMMPS >= 2024.8.29`
- `GROMACS >= 2024`
- `Multiwfn >= 2025`
- `Sobtop >= 1.0`
- `CUDA >= 12.0`
- `PyTorch >= 2.4.0`

### Installation

Clone the repository and install the required dependencies:

```bash
git clone https://github.com/aipacino-0513/AI2EMD.git
cd AI2EMD
pip install -r requirements.txt
```

---

## 🛠 Usage

### 1. Hierarchical Active Learning

Before running the workflow, please modify the configuration file paths in `active_learning/solvent_processor` according to your local environment.

To execute the compositional and conformational active learning iterations:

```bash
# Run Compositional Active Learning
python active_learning_compositional.py --cores 192 --iter_number 1

# Run Conformational Active Learning
python active_learning_conformational.py --cores 192 --iter_number 1
```

### 2. Dynamic Ensemble Selection

This module recommends the optimal inference model for a given system. Taking the EC (Ethylene Carbonate) system as an example:

```bash
python dynamic_ensemble.py -s "O=C1OCCO1" -f test.gro
```

**Output:** The script will output the file path of the recommended optimal inference model.
