#!/usr/bin/env python3
"""
Statistics and plots for the benchmark (daves.benchmark).

Writes into --outdir:
  benchmark_summary.csv    accuracy, agreement, speed, discrimination and repeatability per strategy
  benchmark_tests.csv      Friedman test, Wilcoxon vs DAVES (Holm-adjusted), Cohen's d_z, paired AUC difference
  benchmark_roc.csv / benchmark_pr.csv   curve points
and figures  fig15_benchmark_roc_pr.png, fig16_benchmark_box.png, fig17_benchmark_pareto.png

Usage:
    python -m daves.benchmark_stats --outdir results
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve, roc_auc_score

from daves.benchmark import METHODS

COL = {"Staircase 1-1": "#9a9a9a", "Full threshold 4-2": "#c9a227", "ZEST": "#d9822b", "Primed ZEST": "#8e5ea2",
       "Suprathreshold": "#4a9d8f", "DAVES": "#2f6fdb", "DAVES + C1": "#123f9c"}
ESTIMATORS = [m for m in METHODS if m != "Suprathreshold"]
N_BOOT = 2000
OFFS = {"DAVES + C1": (-62, -16), "DAVES": (8, 4), "Primed ZEST": (-30, 9)}


def score(g):
    """Higher = more abnormal. Suprathreshold has no threshold estimate, so it uses the number of missed points."""
    return g.missed_points.to_numpy() if g.method.iloc[0] == "Suprathreshold" else -g.est_ms.to_numpy()


def sens_at_spec(y, s, spec):
    fpr, tpr, _ = roc_curve(y, s)
    return float(tpr[fpr <= 1 - spec + 1e-12].max())


def icc31(a, b):
    """ICC(3,1), two repeats per subject, consistency."""
    x = np.column_stack([a, b]); n, k = x.shape
    gm = x.mean(); ms_r = k * ((x.mean(1) - gm) ** 2).sum() / (n - 1)
    ss_tot = ((x - gm) ** 2).sum(); ss_r = k * ((x.mean(1) - gm) ** 2).sum()
    ss_c = n * ((x.mean(0) - gm) ** 2).sum(); ms_e = (ss_tot - ss_r - ss_c) / ((n - 1) * (k - 1))
    return float((ms_r - ms_e) / (ms_r + (k - 1) * ms_e))


def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for rank, i in enumerate(o):
        run = max(run, (len(p) - rank) * p[i]); adj[i] = min(1, run)
    return adj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default="results")
    a = ap.parse_args()
    df = pd.read_csv(os.path.join(a.outdir, "benchmark_eyes.csv"))
    r0 = {m: df[(df.method == m) & (df.rep == 0)].sort_values("eye").reset_index(drop=True) for m in METHODS}
    r1 = {m: df[(df.method == m) & (df.rep == 1)].sort_values("eye").reset_index(drop=True) for m in METHODS}
    y = r0["DAVES"].label.to_numpy(); n = len(y)
    rng = np.random.default_rng(11)
    idx = rng.integers(0, n, (N_BOOT, n))
    ci = lambda v: np.percentile(v, [2.5, 97.5])

    rows, roc_pts, pr_pts, aucs = [], [], [], {}
    for m in METHODS:
        g, g1 = r0[m], r1[m]
        s = score(g); aucs[m] = s
        auc = roc_auc_score(y, s)
        auc_bs = [roc_auc_score(y[i], s[i]) for i in idx if 0 < y[i].sum() < len(i)]
        row = dict(method=m, eyes=n, mean_trials=g.n_trials.mean(), mean_duration_s=g.duration_s.mean(),
                   auc=auc, auc_lo=ci(auc_bs)[0], auc_hi=ci(auc_bs)[1],
                   sens_at_90_spec=sens_at_spec(y, s, 0.90), sens_at_95_spec=sens_at_spec(y, s, 0.95),
                   avg_precision=average_precision_score(y, s))
        if m != "Suprathreshold":
            d = g.est_ms - g.true_ms
            rb = [g.point_rmse.to_numpy()[i].mean() for i in idx]
            row.update(point_rmse=g.point_rmse.mean(), rmse_lo=ci(rb)[0], rmse_hi=ci(rb)[1], point_mae=g.point_mae.mean(),
                       bias_ms=d.mean(), loa_halfwidth=1.96 * d.std(ddof=1), pearson_r=float(np.corrcoef(g.est_ms, g.true_ms)[0, 1]),
                       icc=icc31(g.est_ms, g1.est_ms), repeatability_coef=1.96 * float((g.est_ms - g1.est_ms).std(ddof=1)))
        else:
            row.update(icc=icc31(g.missed_points, g1.missed_points))
        rows.append(row)
        fpr, tpr, _ = roc_curve(y, s); roc_pts += [dict(method=m, fpr=f, tpr=t) for f, t in zip(fpr, tpr)]
        pr, rc, _ = precision_recall_curve(y, s); pr_pts += [dict(method=m, recall=c, precision=p) for p, c in zip(pr, rc)]
    S = pd.DataFrame(rows); S.to_csv(os.path.join(a.outdir, "benchmark_summary.csv"), index=False)
    pd.DataFrame(roc_pts).to_csv(os.path.join(a.outdir, "benchmark_roc.csv"), index=False)
    pd.DataFrame(pr_pts).to_csv(os.path.join(a.outdir, "benchmark_pr.csv"), index=False)

    # ---- tests ----
    fr = stats.friedmanchisquare(*[r0[m].point_rmse.to_numpy() for m in ESTIMATORS])
    kendall_w = fr.statistic / (n * (len(ESTIMATORS) - 1))
    tests = [dict(test="Friedman, per-eye point RMSE, 6 estimating strategies", comparison="all", statistic=fr.statistic,
                  p=fr.pvalue, effect=f"Kendall W = {kendall_w:.2f}")]
    others = [m for m in ESTIMATORS if m != "DAVES"]
    ps = []
    for m in others:
        a_, b_ = r0[m].point_rmse.to_numpy(), r0["DAVES"].point_rmse.to_numpy()
        w = stats.wilcoxon(a_, b_); diff = a_ - b_
        ps.append(w.pvalue)
        bs = [diff[i].mean() for i in idx]
        tests.append(dict(test="Wilcoxon signed-rank, per-eye point RMSE", comparison=f"{m} vs DAVES", statistic=w.statistic,
                          p=w.pvalue, effect=f"d_z = {diff.mean() / diff.std(ddof=1):.2f}; mean diff {diff.mean():.2f} dB [{ci(bs)[0]:.2f}, {ci(bs)[1]:.2f}]"))
    adj = holm(ps)
    for t, p_adj in zip(tests[1:], adj):
        t["p_holm"] = p_adj
    # paired bootstrap AUC difference vs DAVES (all comparators incl. suprathreshold)
    for m in [x for x in METHODS if x != "DAVES"]:
        d_bs = []
        for i in idx:
            if 0 < y[i].sum() < len(i):
                d_bs.append(roc_auc_score(y[i], aucs["DAVES"][i]) - roc_auc_score(y[i], aucs[m][i]))
        d0 = roc_auc_score(y, aucs["DAVES"]) - roc_auc_score(y, aucs[m])
        tests.append(dict(test="Paired bootstrap, AUC(DAVES) - AUC(comparator)", comparison=f"{m}", statistic=d0,
                          p=float(2 * min((np.array(d_bs) <= 0).mean(), (np.array(d_bs) >= 0).mean())),
                          effect=f"[{ci(d_bs)[0]:.3f}, {ci(d_bs)[1]:.3f}]"))
    # Wilcoxon on trials, DAVES vs DAVES + C1 and vs Full threshold
    T = pd.DataFrame(tests); T.to_csv(os.path.join(a.outdir, "benchmark_tests.csv"), index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print(S.round(3).to_string(index=False)); print(T.round(4).to_string(index=False))

    # ---- figures ----
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    for m in METHODS:
        g = pd.DataFrame(roc_pts); g = g[g.method == m]
        ax[0].plot(g.fpr, g.tpr, color=COL[m], lw=2 if "DAVES" in m else 1.2, label=f"{m} ({S.set_index('method').loc[m, 'auc']:.2f})")
        g = pd.DataFrame(pr_pts); g = g[g.method == m]
        ax[1].plot(g.recall, g.precision, color=COL[m], lw=2 if "DAVES" in m else 1.2)
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.7); ax[0].set(xlabel="1 - specificity", ylabel="Sensitivity", title="ROC (AUC in brackets)")
    ax[1].axhline(0.5, color="k", ls="--", lw=0.7); ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall", ylim=(0.4, 1.02))
    ax[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "fig15_benchmark_roc_pr.png"), dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4))
    data = [r0[m].point_rmse for m in ESTIMATORS]
    bp = ax.boxplot(data, orientation="horizontal", tick_labels=ESTIMATORS, patch_artist=True, showfliers=False, widths=0.6)
    for patch, m in zip(bp["boxes"], ESTIMATORS):
        patch.set_facecolor(COL[m]); patch.set_alpha(0.75)
    for med in bp["medians"]:
        med.set_color("black")
    ax.invert_yaxis(); ax.set_xlabel("Per-eye point RMSE against the Humphrey field (dB)")
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "fig16_benchmark_box.png"), dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    Si = S.set_index("method")
    for m in ESTIMATORS:
        ax.errorbar(Si.loc[m, "mean_trials"], Si.loc[m, "point_rmse"], yerr=[[Si.loc[m, "point_rmse"] - Si.loc[m, "rmse_lo"]], [Si.loc[m, "rmse_hi"] - Si.loc[m, "point_rmse"]]],
                    fmt="o", color=COL[m], ms=8 if "DAVES" in m else 6, capsize=3)
        ax.annotate(m, (Si.loc[m, "mean_trials"], Si.loc[m, "point_rmse"]), textcoords="offset points", xytext=OFFS.get(m, (6, 6)), fontsize=8)
    ax.set(xlabel="Mean presentations per eye (fewer is faster)", ylabel="Point RMSE (dB, lower is better)")
    ax.set_xlim(0, 800); ax.set_ylim(0, 4.6)
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "fig17_benchmark_pareto.png"), dpi=200); plt.close(fig)
    print("Saved to", a.outdir)


if __name__ == "__main__":
    main()
