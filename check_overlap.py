"""
check_overlap.py — Canonical-structure overlap (leakage) audit.

Checks whether the PFAS panel (si_small.xlsx) is contained in the
pretraining collection (si_large.xlsx) using RDKit canonical SMILES
after salt removal and largest-fragment selection.

Usage:
    python check_overlap.py

Expected input files (same directory as this script):
    si_large.xlsx  (sheet: pcba_cf)   - pretraining collection
    si_small.xlsx  (sheet: pcba_c3f6) - PFAS panel (Cheng & Ng curation)

Output: counts of unique canonical molecules in each set and their
intersection. An intersection equal to the panel size (1,012) means the
panel is a strict subset of the pretraining collection, i.e. any
pretraining without exclusion leaks the full test panel.
"""

import pandas as pd
from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")


def canonical_smiles(smi: str) -> str | None:
    """Return canonical SMILES of the largest desalted fragment, or None."""
    try:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            return None
        # Keep the largest fragment (salt removal / solvent stripping)
        frags = Chem.GetMolFrags(mol, asMols=True)
        if not frags:
            return None
        largest = max(frags, key=lambda m: m.GetNumHeavyAtoms())
        return Chem.MolToSmiles(largest, canonical=True)
    except Exception:
        return None


def load_canonical_set(path: str, sheet: str, smi_col: str = "smiles") -> set:
    df = pd.read_excel(path, sheet_name=sheet)
    canon = df[smi_col].map(canonical_smiles)
    canon = canon.dropna()
    n_raw = len(df)
    n_bad = n_raw - len(canon)
    if n_bad:
        print(f"  WARNING: {n_bad} unparseable SMILES skipped in {path}")
    return set(canon)


def main() -> None:
    print("Loading and canonicalizing structures (RDKit)...")
    large = load_canonical_set("si_large.xlsx", sheet="pcba_cf")
    small = load_canonical_set("si_small.xlsx", sheet="pcba_c3f6")

    inter = large & small
    print(f"Unique canonical molecules in pretraining collection: {len(large)}")
    print(f"Unique canonical molecules in PFAS panel:             {len(small)}")
    print(f"Overlap (potential leakage):                          {len(inter)}")
    if len(inter) == len(small):
        print("=> The ENTIRE PFAS panel is contained in the pretraining "
              "collection. Decontamination (removal of these compounds) "
              "is REQUIRED before pretraining.")
    elif inter:
        print("=> PARTIAL overlap. Remove these compounds before pretraining.")
    else:
        print("=> No overlap. Pretraining collection is clean.")


if __name__ == "__main__":
    main()
