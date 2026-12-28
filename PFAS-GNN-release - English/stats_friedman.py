"""
stats_friedman.py — Cross-assay statistical comparison of the four models.

Friedman test (assays as blocks, models as treatments) followed by
Nemenyi post-hoc pairwise comparisons, separately for AUROC and AUC-PR,
following Ash et al. (2025, DOI: 10.1021/acs.jcim.5c01609) and Demsar
(2006).

Usage:
    python stats_friedman.py

Input  : Table_stats_seed42_per_assay.csv (same directory as this script)
         one row per assay, columns:
           assay, scratch_AUROC, pretrained_AUROC, finetuned_AUROC, rf_AUROC,
                  scratch_AUPRC,  pretrained_AUPRC,  finetuned_AUPRC,  rf_AUPRC
Output : stats_summary.txt with the omnibus result, average ranks,
         Nemenyi pairwise p-values and the critical difference (CD);
         also printed to stdout. Critical-difference diagrams are drawn
         by make_cd_diagrams.py using the same input table.
"""

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata
import scikit_posthocs as sp
from scikit_posthocs import posthoc_nemenyi_friedman

MODELS = ["pretrained", "finetuned", "rf", "scratch"]
NICE = {"pretrained": "GNN pretrained (zero-shot)",
        "finetuned": "GNN pretrained + fine-tuned",
        "rf": "Random forest",
        "scratch": "GNN scratch"}

# Nemenyi q_alpha for k = 4 models at alpha = 0.05 (two-tailed, infinite N)
Q_ALPHA = 2.569


def average_ranks(df: pd.DataFrame, metric: str) -> pd.Series:
    """Average ranks across assays; higher metric value = better = rank 1."""
    ranks = np.apply_along_axis(lambda r: rankdata(-r), 1,
                                df[[f"{m}_{metric}" for m in MODELS]].values)
    return pd.Series(ranks.mean(axis=0), index=MODELS)


def analyze(df: pd.DataFrame, metric: str, out) -> None:
    cols = [f"{m}_{metric}" for m in MODELS]
    sub = df.dropna(subset=cols)
    n_assays, k = len(sub), len(MODELS)
    stat, p = friedmanchisquare(*[sub[c].values for c in cols])
    ranks = average_ranks(sub, metric)
    cd = Q_ALPHA * np.sqrt(k * (k + 1) / (6.0 * n_assays))

    nemenyi = posthoc_nemenyi_friedman(sub[cols].values)
    nemenyi.index = nemenyi.columns = MODELS

    out.append(f"=== {metric} (scaffold split, seed 42; n = {n_assays} assays, "
               f"k = {k} models) ===")
    out.append(f"Friedman chi-square({k-1}) = {stat:.2f}, p = {p:.2e}")
    out.append("Average ranks (lower = better):")
    for m in MODELS:
        out.append(f"  {NICE[m]:<32} {ranks[m]:.2f}")
    out.append(f"Critical difference (CD, alpha = 0.05) = {cd:.2f}")
    out.append("Nemenyi post-hoc pairwise p-values:")
    for i, a in enumerate(MODELS):
        for b in MODELS[i + 1:]:
            out.append(f"  {NICE[a]:<32} vs {NICE[b]:<32} p = {nemenyi.loc[a, b]:.4f}")
    sig = ranks.index[ranks.max() == ranks]
    out.append("")
    return None


def main() -> None:
    df = pd.read_csv("Table_stats_seed42_per_assay.csv")
    lines = []
    for metric in ["AUROC", "AUPRC"]:
        analyze(df, metric, lines)
    text = "\n".join(lines)
    print(text)
    with open("stats_summary.txt", "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print("\nSummary written to stats_summary.txt")


if __name__ == "__main__":
    main()
