# CAREMed

CAREMed (Role-Guided Patient Evolution Modeling and Context-Guided Molecular Representation for Medication Recommendation) models the changing roles of diagnoses, procedures, and medications across hospital visits. It combines a patient's visit history with molecular and clinical medication representations to predict a medication set for the current visit.

## Environment

Run the commands below from the repository root. The reference environment uses Python 3.10 and PyTorch 2.3.1.

```bash
conda create -n caremed python=3.10
conda activate caremed
python -m pip install -r requirements.txt
```

For GPU training, install the PyTorch 2.3.1 build that matches your system using the [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/#v231). The entry point selects CUDA when available. Use `--device cpu` to force CPU execution or `--device cuda:0` to select a GPU explicitly.

## Data access

This repository contains the code needed to regenerate CAREMed's inputs locally. Each user obtains the raw data directly from PhysioNet through their own credentialed account and completes the training and data use agreement requirements for the dataset.

- [MIMIC-III v1.4 on PhysioNet](https://physionet.org/content/mimiciii/1.4/)
- [MIMIC-IV on PhysioNet](https://physionet.org/content/mimiciv/)
- [MIMIC data access instructions](https://mimic.mit.edu/docs/faq/how-to-get-access.html)

Use the original file hierarchy shown below. Both `.csv` and `.csv.gz` are accepted. For MIMIC-IV, the [v2.2 release](https://physionet.org/content/mimiciv/2.2/) provides the expected `hosp/` and `icu/` layout.

```text
data/
  raw/
    mimic3/
      ADMISSIONS.csv.gz
      DIAGNOSES_ICD.csv.gz
      PRESCRIPTIONS.csv.gz
      PROCEDURES_ICD.csv.gz
    mimic4/
      hosp/
        admissions.csv.gz
        diagnoses_icd.csv.gz
        prescriptions.csv.gz
        procedures_icd.csv.gz
      icu/
        icustays.csv.gz
  mappings/
    drug-atc.csv
    drug-DDI.csv
    ndc2atc_level4.csv
    ndc2rxnorm_mapping.txt
    idx2SMILES.pkl
```

Obtain the auxiliary drug mappings individually from Carmen. Extract each archive into `data/mappings/` so the extracted files have the names above.

| Local filename | Source |
| --- | --- |
| `drug-atc.csv` | [Carmen drug-atc.zip](https://github.com/bit1029public/Carmen/blob/main/data/drug-atc.zip) |
| `drug-DDI.csv` | [Carmen drug-DDI.rar](https://github.com/bit1029public/Carmen/blob/main/data/drug-DDI.rar) |
| `ndc2atc_level4.csv` | [Carmen ndc2atc_level4.zip](https://github.com/bit1029public/Carmen/blob/main/data/ndc2atc_level4.zip) |
| `ndc2rxnorm_mapping.txt` | [Carmen ndc2rxnorm_mapping.zip](https://github.com/bit1029public/Carmen/blob/main/data/ndc2rxnorm_mapping.zip) |
| `idx2SMILES.pkl` | [Carmen idx2SMILES.pkl](https://github.com/bit1029public/Carmen/blob/main/data/idx2SMILES.pkl) |

For the molecular mapping, you can also supply `data/mappings/atc4_smiles.csv` with columns `atc4` and `smiles`, one row per ATC level-4 code and molecular structure.

## Prepare data and train

Choose the block for your dataset. The preprocessing script builds medication mappings, visit sequences, vocabularies, and adjacency matrices from the raw tables. `A_main.py` assigns the first two-thirds of patients to training, then divides the remainder between testing and validation in that order. It builds code co-occurrence graphs from the training patients and generates diagnosis, procedure, and historical medication roles for each visit prefix before starting training.

### MIMIC-III

```bash
python preprocessing/prepare_records.py --mimic 3 --raw-dir data/raw/mimic3 --mapping-dir data/mappings --output-dir data/processed/mimic3
python A_main.py --mimic 3
python A_main.py --mimic 3 --test
```

### MIMIC-IV

```bash
python preprocessing/prepare_records.py --mimic 4 --raw-dir data/raw/mimic4 --mapping-dir data/mappings --output-dir data/processed/mimic4
python A_main.py --mimic 4
python A_main.py --mimic 4 --test
```

- Training runs for up to 50 epochs by default and selects `best.model` by validation Jaccard score. Epoch metrics are written to `metrics.csv`.
- Each run generates its role files under `outputs/mimic3/roles/` or `outputs/mimic4/roles/`. Test mode evaluates the best checkpoint on the held-out patients.
- Use `--data-dir` to locate processed inputs elsewhere, and `--output-dir` to select a different run directory. Use the same `--mimic`, `--dim`, and `--ffn-multiple` values when evaluating a checkpoint. To resume training, pass `--checkpoint` and set `--epochs` to the desired total.
- The selected PhysioNet release and auxiliary mapping versions affect the resulting cohort and vocabulary. Keep those inputs, generated records, role files, and trained checkpoints local under the applicable data use agreement.

## Repository layout

| Path | Purpose |
| --- | --- |
| `A_main.py` | Role preparation, training, and held-out evaluation |
| `model.py`, `layers.py` | CAREMed model and graph/temporal layers |
| `util.py` | Molecular inputs, visit batching, and metrics |
| `preprocessing/prepare_records.py` | Raw MIMIC and drug mapping preprocessing |
| `preprocessing/prepare_graphs.py` | Patient splits, co-occurrence graphs, and visit role generation |

## Citation and acknowledgments

The data preparation follows the [Carmen preprocessing workflow](https://github.com/bit1029public/Carmen), and the temporal and graph layers draw on [Chet](https://github.com/LuChang-CS/Chet) and [FAGCN](https://github.com/bdy9527/FAGCN). Please also cite the PhysioNet release used in your experiments.
