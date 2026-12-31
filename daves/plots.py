#!/usr/bin/env python3
"""
Figures 7 to 11 of the paper from <outdir>/replay_eyes.csv (plus technical_stats.csv / severity_strata.csv).

  fig07_roc.png  fig08_pr.png  fig09_box.png  fig10_forest.png  fig11_severity.png

Usage:
    python -m daves.plots --outdir results
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from daves.replay_uwhvf import roc
from daves.technical_stats import split_methods

GREY, ACCENT = "#9a9a9a", "#2f6fdb"


def pr_curve(y, score):
    order = np.argsort(-np.asarray(score))
    ys = np.asarray(y)[order]
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    rec = tp / ys.sum()
    ap = float(np.sum(np.diff(np.concatenate([[0], rec])) * prec))
    return np.concatenate([[0], rec]), np.concatenate([[1], prec]), ap


def _clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def fig_roc_pr(S, G, outdir):
    y = S.label.to_numpy()
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    for name, g, c in (("Fixed staircase", S, GREY), ("DAVES", G, ACCENT)):
        fpr, tpr, auc = roc(y, -g.est_ms)
        ax.plot(fpr, tpr, color=c, label=f"{name} (AUC {auc:.3f})")
    fpr, tpr, ub = roc(y, -G.true_ms_hfa)
    ax.plot(fpr, tpr, color="k", lw=0.8, ls=":", label=f"Full-range truth ({ub:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.6)
    ax.set(xlabel="1 - specificity", ylabel="Sensitivity")
    ax.legend(frameon=False, loc="lower right")
    _clean(ax); fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig07_roc.png"), dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    for name, g, c in (("Fixed staircase", S, GREY), ("DAVES", G, ACCENT)):
        rec, prec, ap = pr_curve(y, -g.est_ms)
        ax.plot(rec, prec, color=c, label=f"{name} (AP {ap:.3f})")
    ax.axhline(y.mean(), color="k", lw=0.6, ls="--", label="No skill")
    ax.set(xlabel="Recall", ylabel="Precision", ylim=(0, 1.02))
    ax.legend(frameon=False, loc="lower left")
    _clean(ax); fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig08_pr.png"), dpi=200); plt.close(fig)


def fig_box(S, G, outdir):
    fig, ax = plt.subplots(figsize=(6.4, 3))
    bp = ax.boxplot([S.point_rmse, G.point_rmse], orientation="horizontal", whis=1.5, widths=0.5, patch_artist=True,
                    tick_labels=["Fixed staircase", "DAVES"], medianprops=dict(color="k", lw=2),
                    flierprops=dict(marker="o", markersize=4, markerfacecolor="none"))
    for patch, c in zip(bp["boxes"], (GREY, ACCENT)):
        patch.set_facecolor(c); patch.set_alpha(0.5)
    ax.set_xlabel("Point-wise RMSE per eye (dB)")
    _clean(ax); fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig09_box.png"), dpi=200); plt.close(fig)


def fig_forest(tech, outdir):
    t = tech.set_index("metric")
    rows = [("Point-wise error (RMSE)", "point_rmse"), ("Trials presented", "n_trials"), ("Test time", "duration_s")]
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    for i, (lab, m) in enumerate(rows):
        base = t.loc[m, "staircase"]
        est, lo, hi = (t.loc[m, c] / base * 100 for c in ("diff", "diff_lo", "diff_hi"))
        ax.errorbar(est, i, xerr=[[est - lo], [hi - est]], fmt="o", color=ACCENT, capsize=4)
        ax.text(hi + 1.5, i, f"{est:.0f}% ({lo:.0f} to {hi:.0f})", va="center", fontsize=8)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.invert_yaxis()
    ax.axvline(0, color="k", lw=0.6); ax.set_xlim(0, 85)
    ax.set_xlabel("Reduction with DAVES (%), 95% bootstrap interval")
    _clean(ax); fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig10_forest.png"), dpi=200); plt.close(fig)


def fig_severity(sev, outdir):
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    x = np.arange(len(sev)); w = 0.36
    for off, col, name, c in ((-w / 2, "rmse_staircase", "Fixed staircase", GREY), (w / 2, "rmse_daves", "DAVES", ACCENT)):
        bars = ax.bar(x + off, sev[col], w, color=c, label=name)
        for b, v in zip(bars, sev[col]):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r.lo:.0f} to {r.hi:.0f} dB\n{r.n} eyes" for r in sev.itertuples()])
    ax.set_ylabel("Mean point-wise RMSE (dB)")
    ax.set_xlabel("True mean sensitivity (clipped at the display ceiling)")
    ax.legend(frameon=False); _clean(ax)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig11_severity.png"), dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default="results")
    a = ap.parse_args()
    S, G = split_methods(pd.read_csv(os.path.join(a.outdir, "replay_eyes.csv")))
    fig_roc_pr(S, G, a.outdir)
    fig_box(S, G, a.outdir)
    fig_forest(pd.read_csv(os.path.join(a.outdir, "technical_stats.csv")), a.outdir)
    fig_severity(pd.read_csv(os.path.join(a.outdir, "severity_strata.csv")), a.outdir)
    print("Saved fig07 to fig11 in", a.outdir)


if __name__ == "__main__":
    main()
