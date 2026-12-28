# PFAS-GNN: Leakage-controlled transfer learning and chemical-space-aware routing for PFAS toxicity prediction

Code, decontaminated data splits, and trained model weights for the manuscript
**"Chemical-space-aware routing for improved PFAS toxicity prediction: large-scale pretraining, conditional fine-tuning, and leakage control"**.

Archived on Zenodo (DOI: [10.5281/zenodo.22869943](https://doi.org/10.5281/zenodo.22869943)).

## Contents

- `train_pfas.py` — main pipeline: cleaning, homolog-aware scaffold splitting, scratch / pretrained / fine-tuned Chemprop D-MPNN training, per-assay evaluation
- `check_overlap.py` — canonical-structure leakage audit between the pretraining collection and the PFAS panel (RDKit canonical SMILES, salt removal, largest-fragment selection)
- `baseline_rf.py` — Morgan-fingerprint (2048-bit, radius 2) random-forest baseline (300 trees, class-weighted), reports AUROC and AUC-PR
- `stats_friedman.py` — Friedman test + Nemenyi post-hoc comparison across assays (reads `Table_stats_seed42_per_assay.csv`, writes `stats_summary.txt`)
- `make_cd_diagrams.py` — critical-difference diagrams (Figure 3A/3B of the manuscript), same input table
- `make_fig1.py`, `make_figures.py`, `make_fig3.py`, `make_radar_admet.py` — manuscript figure generation
- `pfas_router_v2.py`, `route_test_v2.py`, `route_test_drugs.py` — chemical-space-aware routing rule and its validation (86 held-out PFAS; 368 approved drugs)
- `run_web_patched.py` — ADMET-AI v2.0.1 launcher with the percentile patch and radar routing
- `data/` — raw source tables and decontaminated train/validation/test splits (see *Data provenance and availability* below)
- `models/` — decontaminated pretrained checkpoint and the two fine-tuned PFAS panel checkpoints (scaffold split and random split; used as a two-model ensemble in the deployed panel)
- `results/`, `figures/` — per-assay metrics and manuscript figures
- `scripts/check_ascii.py` — CI check that source files stay ASCII-only

## Data provenance and availability

**PFAS panel (fine-tuning / evaluation).** 1,012 PFAS compounds with readouts on
26 PCBA/Tox21 assay endpoints, as curated by Cheng & Ng (2019, DOI:
[10.1021/acs.est.9b04833](https://doi.org/10.1021/acs.est.9b04833)) from PubChem
BioAssay data. File: `data/si_small.xlsx` (sheet `pcba_c3f6`). Note: this panel is
**not** distributed as part of MoleculeNet; the underlying assay endpoints are
publicly available from PubChem (assay IDs listed in Table S1 of the manuscript)
and are mirrored by the DeepChem/MoleculeNet collection (Wu et al., *Chem. Sci.*
2018, 9, 513–530, DOI: [10.1039/C7SC02664A](https://doi.org/10.1039/C7SC02664A);
documentation:
https://deepchem.readthedocs.io/en/latest/api_reference/moleculenet.html).

**Pretraining collection.** All tested compounds from the same 26-assay
collection, EXCLUDING the PFAS panel. File: `data/si_large.xlsx` (sheet `pcba_cf`).
Processing chain (reproduced by `python train_pfas.py large random`):

```
60,027 raw records
-> 60,019 after salt removal, largest-fragment selection, canonical-SMILES dedup
-> 59,007 after removing the 1,012 PFAS panel compounds
   (canonical-structure overlap check: check_overlap.py)
-> 47,205 unique canonical structures
-> random split (seed 42): 42,484 train / 4,721 validation (early stopping only)
```

No test set is carved from the pretraining collection. The decontaminated split
(`train.csv`, `val.csv`, `splits.json`) is archived in `PFAS_large_clean_random/`
on Zenodo (DOI: 10.5281/zenodo.22869943).

**Splits.** The PFAS panel is partitioned under two regimes: a random split
(seed 42; 809 train / 101 validation / 102 test) and a scaffold split based on
perfluoroalkyl chain-length groups (565 groups), repeated with three independent
seeds (seed 42: 829/86/97; seed 2: 823/107/82; seed 3: 717/209/86). Split
membership for every compound is defined by the files above — no hidden
preprocessing remains.

## Environments

Two pinned environments are provided:

- **`environment.yml`** (conda, Python 3.12) — main environment for all training,
  evaluation, and statistical analyses (chemprop 2.3.1, rdkit, scikit-learn,
  scipy, scikit-posthocs, pandas, openpyxl, matplotlib, flask).
  `requirements.txt` provides the same package set for pip users.
- **`environment_inference.yml`** (Python 3.8, chemprop 1.7.1) — minimal legacy
  environment, only needed to load the originally released panel checkpoint
  (`model_0.pt`, saved under chemprop 1.x) inside ADMET-AI. Checkpoints trained
  with chemprop 2.x do not require it. (The two environments coexist because the
  chemprop 2.x checkpoint format is not backward-compatible with 1.x.)

## Reproducing the results

```bash
# 1. Create the environment
conda env create -f environment.yml && conda activate pfas-gnn
# (pip alternative) python -m venv venv && venv\Scripts\activate && pip install -r requirements.txt

# 2. Download data and model weights from Zenodo (DOI: 10.5281/zenodo.22869943)
#    and unzip into the repository root so that data/si_small.xlsx,
#    data/si_large.xlsx and PFAS_large_clean_random/ sit next to train_pfas.py

# 3. Leakage audit (expect: overlap = 1,012 = full panel)
python check_overlap.py

# 4. Re-run training + evaluation (scaffold split, seed 42, fine-tuning from
#    the decontaminated pretrained checkpoint)
python train_pfas.py small scaffold PFAS_large_clean_random/model_0/best.pt

# 5. Random-forest baseline
python baseline_rf.py

# 6. Statistical analysis (Friedman + Nemenyi, Table_stats_seed42_per_assay.csv)
python stats_friedman.py        # writes stats_summary.txt
python make_cd_diagrams.py      # writes Fig_CD_diagram_AUROC.png / Fig_CD_diagram_AUPRC.png
```

Note: loading the legacy checkpoint `model_0.pt` (chemprop 1.x) for inference
inside ADMET-AI requires `environment_inference.yml` (Python 3.8, chemprop 1.7.1).

## Statistical comparison

Per-assay AUROC and AUC-PR of the four models (GNN scratch, GNN pretrained
zero-shot, GNN pretrained + fine-tuned, Morgan-fingerprint random forest) on the
identical seed-42 scaffold test set (97 compounds) are given in
`Table_stats_seed42_per_assay.csv` (21 evaluable assays with >= 10 test-set
positives). Friedman test with Nemenyi post-hoc correction (CD = 1.02,
alpha = 0.05): the scratch model is significantly inferior to each of the other
three models (AUROC: chi-square(3) = 29.24, p < 0.0001; AUC-PR:
chi-square(3) = 19.24, p = 0.0002), while the pretrained, fine-tuned and
random-forest models are mutually indistinguishable. See Figures 3A/3B of the
manuscript and `stats_summary.txt`.

## Deployment

The fine-tuned PFAS panel (scaffold- and random-split checkpoints as a two-model
ensemble) is registered as a custom model directory (`PFAS_Tox21_Panel`) within
ADMET-AI v2.0.1 ([https://admet.ai](https://admet.ai); Swanson et al., 2024, DOI:
[10.1093/bioinformatics/btae416](https://doi.org/10.1093/bioinformatics/btae416)).
The structural routing rule (RDKit) directs PFAS-like molecules to this panel and
all other molecules to the standard drug-oriented ADMET model.

## License and citation

Code is released under the license in `LICENSE`. If you use this repository,
please cite the manuscript and the Zenodo archive (DOI:
[10.5281/zenodo.22869943](https://doi.org/10.5281/zenodo.22869943)).
