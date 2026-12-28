# -*- coding: utf‑8 -*-
"""
PFAS 26‑assay multi‑task GNN training script (Chemprop)
Usage: py ‑3.12 train_pfas.py small   ← run first (PFAS‑specific model)
      py ‑3.12 train_pfas.py large   ← run afterwards (general‑purpose baseline model; GPU recommended on Colab)
"""
CHEMPROP = r"C:\Users\HUAWEI\AppData\Local\Programs\Python\Python312\Scripts\chemprop.exe"
import sys, os, subprocess, glob, random
import pandas as pd
from rdkit import Chem
from rdkit.Chem import SaltRemover
from rdkit import RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog('rdApp.*')
# ========== Only edit this block: input filename and sheet name ==========
CONFIG = {
    "small": {"file": "si_small.xlsx", "sheet": "pcba_c3f6", "out": "PFAS_small"},
    "large": {"file": "si_large.xlsx", "sheet": "pcba_cf",   "out": "PFAS_large_clean"},
}
# ========================================================================
mode = sys.argv[1] if len(sys.argv) > 1 else "small"
cfg = CONFIG[mode]
print(f"Mode: {mode} | File: {cfg['file']} | Sheet: {cfg['sheet']}")
# ---------- 1. Load dataset ----------
df = pd.read_excel(cfg["file"], sheet_name=cfg["sheet"])
smiles_col = [c for c in df.columns if c.lower() == "smiles"][0]
task_cols = [c for c in df.columns if c.startswith("PCBA")]
print(f"Raw dataset: {len(df)} rows × {len(task_cols)} tasks")
# ---------- 2. Preprocessing: desalt, standardization, deduplication ----------
remover = SaltRemover.SaltRemover()
def clean(smi):
    mol = Chem.MolFromSmiles(str(smi))
    if mol is None: return None
    mol = remover.StripMol(mol)
    frags = Chem.GetMolFrags(mol, asMols=True)
    mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    return Chem.MolToSmiles(mol)
df["smiles"] = df[smiles_col].apply(clean)
df = df.dropna(subset=["smiles"]).drop_duplicates(subset=["smiles"])
df = df.set_index("smiles")
print(f"After cleaning: {len(df)} unique molecules")
# ---- Decontamination: remove all small‑set molecules from large training set (prevent data leakage) ----
if mode == "large":
    raw_small = pd.read_excel(CONFIG["small"]["file"],
                              sheet_name=CONFIG["small"]["sheet"])["smiles"]
    small_clean = set(raw_small.astype(str).apply(clean).dropna())
    before = len(df)
    df = df[~df.index.isin(small_clean)]
    print(f"Decontamination: removed {before ‑ len(df)} small‑set molecules; remaining {len(df)}")
# ---------- 3. Anti‑homologue‑leakage dataset splitting ----------
# Cyclic molecules grouped by Murcko scaffold; acyclic PFAS (majority!) grouped by carbon‑chain length
# → homologues of identical chain length never co‑occur in train and test partitions
def group_key(smi):
    mol = Chem.MolFromSmiles(smi)
    scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    if scaf: return "S_" + scaf
    return f"C_{mol.GetNumHeavyAtoms()}"   # acyclic → group by heavy‑atom count (≈ chain length)
SPLIT_MODE = sys.argv[2] if len(sys.argv) > 2 else "scaffold"
FT_CKPT = sys.argv[3] if len(sys.argv) > 3 else ""
if SPLIT_MODE == "random":
    df["grp"] = [f"R_{i}" for i in range(len(df))]   # each molecule forms independent group = random split
else:
    df["grp"] = [group_key(s) for s in df.index]
groups = list(df.groupby("grp").indices.keys())
random.seed(42); random.shuffle(groups)
n = len(groups)
g_train = set(groups[:int(0.8*n)]); g_val = set(groups[int(0.8*n):int(0.9*n)])
train_df = df[df["grp"].isin(g_train)].drop(columns=["grp"])
val_df   = df[df["grp"].isin(g_val)].drop(columns=["grp"])
test_df  = df[~df.index.isin(train_df.index) & ~df.index.isin(val_df.index)].drop(columns=["grp"])
print(f"Partition: train={len(train_df)}, val={len(val_df)}, test={len(test_df)} (total groups={n})")
train_df.to_csv("train.csv"); val_df.to_csv("val.csv"); test_df.to_csv("test.csv")
# ---------- 4. Chemprop multi‑task training ----------
tasks = " ".join(task_cols)
cmd = (f'"{CHEMPROP}" train --data‑path train.csv '
       f'--smiles‑column smiles --target‑columns {tasks} '
       f'--task‑type classification '
       f'{"--checkpoint " + FT_CKPT + " " if FT_CKPT else ""}'
       f'--split‑sizes 0.9 0.1 0.0 '
       f'--epochs 100 --patience 10 --output‑dir ./{cfg["out"]}_{SPLIT_MODE}')
print("\nStart training (small dataset ~20‑40 minutes on CPU)...\n")
subprocess.run(cmd, shell=True)
# ---------- 5. Evaluation: per‑task AUC / AUPRC ----------
ckpt_all = glob.glob(f'./{cfg["out"]}_{SPLIT_MODE}/**/*.pt', recursive=True)
best = [c for c in ckpt_all if 'best' in os.path.basename(c)]
ckpt = (best or ckpt_all)
if not ckpt:
    print("Model file not found; training may have failed. Please send above error messages"); sys.exit(1)
ckpt = ckpt[0]
print("Model checkpoint: ", ckpt)
pd.DataFrame({"smiles": test_df.index}).to_csv("test_smiles.csv", index=False)
subprocess.run(f'"{CHEMPROP}" predict --test‑path test_smiles.csv '
               f'--model‑path {ckpt} --preds‑path test_preds.csv', shell=True)
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
preds = pd.read_csv("test_preds.csv", index_col=0)
rows = []
for t in task_cols:
    y = test_df[t].values
    mask = (~pd.isna(y)) & (~pd.isna(preds[t].values)) if t in preds.columns else (~pd.isna(y))
    y = y[mask]
    if len(y) > 10 and len(np.unique(y)) == 2:
        rows.append({"Task": t, "n": len(y), "Positive rate": round(y.mean(),3),
                     "AUC": round(roc_auc_score(y, preds.loc[mask, t]), 3),
                     "AUPRC": round(average_precision_score(y, preds.loc[mask, t]), 3)})
report = pd.DataFrame(rows).sort_values("AUC", ascending=False)
print("\n===== Per‑task test‑set evaluation =====")
print(report.to_string(index=False))
print(f"\nMean AUC = {report['AUC'].mean():.3f}  Mean AUPRC = {report['AUPRC'].mean():.3f}")
print(f"(Reference: Cheng & Ng reported state‑of‑the‑art mean AUC ≈ 0.916)")
# ---- Training‑set evaluation (for model diagnosis) ----
pd.DataFrame({"smiles": train_df.index}).to_csv("train_smiles.csv", index=False)
subprocess.run(f'"{CHEMPROP}" predict --test‑path train_smiles.csv '
               f'--model‑path {ckpt} --preds‑path train_preds.csv', shell=True)
tr_preds = pd.read_csv("train_preds.csv", index_col=0)
tr_aucs = []
for t in task_cols:
    y = train_df[t].values
    mask = (~pd.isna(y)) & (~pd.isna(tr_preds[t].values))
    y = y[mask]
    if len(y) > 10 and len(np.unique(y)) == 2:
        tr_aucs.append(roc_auc_score(y, tr_preds.loc[mask, t]))
print(f"\n>>> Diagnosis: training‑set mean AUC = {sum(tr_aucs)/len(tr_aucs):.3f}")
report.to_csv(f"report_{mode}_{SPLIT_MODE}.csv", index=False)
print(f"\nCompleted! Model checkpoint file: {ckpt}")
print("Register as ADMET‑AI sub‑model: copy this file into models_dir/PFAS_26assay/ folder")