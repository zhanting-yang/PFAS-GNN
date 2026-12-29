# -*- coding: utf-8 -*-
"""Critical difference (CD) diagrams + Friedman/Nemenyi statistics for the PFAS panel.

Protocol A (seed-42 single split): every model is evaluated on the SAME scaffold
test set (97 compounds, seed 42), so the per-assay comparison is apples-to-apples.

Input (same folder):
    Table_stats_seed42_per_assay.csv   (21 assays x 4 models x {AUROC, AUC-PR})
Outputs:
    Fig_CD_diagram_AUROC.png / Fig_CD_diagram_AUPRC.png
    stats_summary.txt

Requires: pandas, numpy, scipy, scikit-posthocs, matplotlib
Run:      python make_cd_diagrams.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import scikit_posthocs as sp

MODELS = ["GNN scratch", "GNN pretrained (no PFAS)", "GNN pretrained + FT", "Random forest"]
Q_ALPHA = 2.569  # Nemenyi critical q for k = 4, alpha = 0.05
INPUT = "Table_stats_seed42_per_assay.csv"


def analyse(df, metric, fig_name):
    cols = [f"{m} {metric}" for m in MODELS]
    d = df.dropna(subset=cols)
    X = d[cols].values
    fr = stats.friedmanchisquare(*[X[:, i] for i in range(X.shape[1])])
    avg_ranks = np.apply_along_axis(lambda r: stats.rankdata(-r), 1, X).mean(0)
    ph = sp.posthoc_nemenyi_friedman(X)
    ph.index = ph.columns = MODELS
    cd = Q_ALPHA * np.sqrt(len(MODELS) * (len(MODELS) + 1) / (6 * len(d)))
    cd_diagram(list(zip(MODELS, avg_ranks)), cd, ph, metric, len(d), fig_name)
    return [
        f"=== {metric} ===",
        f"assays (blocks): {len(d)}",
        f"Friedman chi2(3) = {fr.statistic:.2f}, p = {fr.pvalue:.4f}",
        "average ranks: " + ", ".join(f"{m} {r:.2f}" for m, r in zip(MODELS, avg_ranks)),
        f"CD (alpha=0.05) = {cd:.2f}",
        "Nemenyi pairwise p:\n" + ph.round(3).to_string(),
        "",
    ]


def cd_diagram(ranks, cd, ph, metric, n_assays, fname):
    """Demšar-style CD diagram with clique bars from Nemenyi p-values."""
    ranks = sorted(ranks, key=lambda x: x[1])
    k = len(ranks)
    lo, hi = 1.0, float(k)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.set_xlim(lo - 1.9, hi + 1.9)
    ax.set_ylim(-1.15, 2.1)
    ax.axis("off")
    y0 = 0.0
    ax.plot([lo, hi], [y0, y0], "k-", lw=1)
    for r in range(1, k + 1):
        ax.plot([r, r], [y0, y0 - 0.07], "k-", lw=1)
        ax.text(r, y0 - 0.2, str(r), ha="center", va="top", fontsize=11)
    ax.text((lo + hi) / 2, y0 - 0.5, "Average rank (lower = better)", ha="center", fontsize=11)
    # CD scale bar
    ax.plot([lo, lo + cd], [1.85, 1.85], "k-", lw=2.5)
    ax.plot([lo, lo], [1.77, 1.93], "k-", lw=1.2)
    ax.plot([lo + cd, lo + cd], [1.77, 1.93], "k-", lw=1.2)
    ax.text(lo + cd / 2, 1.93, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=11)
    # clique bars: group models connected by non-significant pairwise p (>=0.05)
    names = [r[0] for r in ranks]
    # find maximal leading clique: models whose pairwise p with the best model >= 0.05
    clique = [names[0]]
    for m in names[1:]:
        if all(ph.loc[m, c] >= 0.05 for c in clique):
            clique.append(m)
    rank_of = dict(ranks)
    rmin = min(rank_of[m] for m in clique)
    rmax = max(rank_of[m] for m in clique)
    ax.plot([rmin, rmax], [1.15, 1.15], "k-", lw=3)
    ax.text((rmin + rmax) / 2, 1.22, "not significantly different", ha="center",
            fontsize=9.5, style="italic", color="#333")
    # labels: better half left, worse half right (vertical rise then horizontal run,
    # standard Demšar geometry — no slanted crossing lines)
    n_left = k // 2
    yl = [0.62, 0.30]
    li = ri = 0
    for i, (lab, rk) in enumerate(ranks):
        if i < n_left:
            y = yl[li]; li += 1
            xe = lo - 0.25
            ax.plot([rk, rk], [y0, y], "k-", lw=0.8)      # vertical up from the rank
            ax.plot([rk, xe], [y, y], "k-", lw=0.8)       # horizontal to the label column
            ax.plot([xe, xe - 0.12], [y, y], "k-", lw=0.8)
            ax.text(xe - 0.18, y, f"{lab} ({rk:.2f})", ha="right", va="center", fontsize=10.5)
        else:
            y = yl[ri]; ri += 1
            xe = hi + 0.25
            ax.plot([rk, rk], [y0, y], "k-", lw=0.8)
            ax.plot([rk, xe], [y, y], "k-", lw=0.8)
            ax.plot([xe, xe + 0.12], [y, y], "k-", lw=0.8)
            ax.text(xe + 0.18, y, f"{lab} ({rk:.2f})", ha="left", va="center", fontsize=10.5)
    ax.set_title(
        f"Critical difference diagram — scaffold-split {metric} across {n_assays} assays (seed 42)\n"
        f"(Friedman + Nemenyi, α = 0.05)",
        fontsize=11.5, pad=8)
    fig.tight_layout()
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", fname)


if __name__ == "__main__":
    df = pd.read_csv(INPUT)
    out = []
    out += analyse(df, "AUROC", "Fig_CD_diagram_AUROC.png")
    out += analyse(df, "AUC-PR", "Fig_CD_diagram_AUPRC.png")
    with open("stats_summary.txt", "w") as f:
        f.write("\n".join(out))
    print("\n".join(out))
