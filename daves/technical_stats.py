#!/usr/bin/env python3
"""
Technical statistics on the replay results (Section 7.6 of the paper).

Reads  <outdir>/replay_eyes.csv  (written by daves.replay_uwhvf) and writes
  technical_stats.csv   paired bootstrap CIs, Wilcoxon tests, Cohen's d_z, AUC difference
  agreement.csv         bias, Bland-Altman limits, correlation, slope of difference on truth
  severity_strata.csv   bias and RMSE by true mean sensitivity (clipped)

Usage:
    python -m daves.technical_stats --outdir results
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

from daves.replay_uwhvf import roc, sens_at_spec

STRATA_EDGES = [0, 10, 15, 18, 19.01]  # dB, last bin = at the 19 dB display ceiling


def _ci(x):
    return np.percentile(x, [2.5, 97.5])


def paired_table(S, G, n_boot=2000, seed=7):
    rng = np.random.default_rng(seed)
    n = len(S)
    idx = rng.integers(0, n, (n_boot, n))
    rows = []
    for col in ("point_rmse", "n_trials", "duration_s"):
        a, b = S[col].to_numpy(), G[col].to_numpy()
        bs = np.array([(a[i].mean(), b[i].mean(), (a[i] - b[i]).mean()) for i in idx])
        diff = a - b
        rows.append(dict(metric=col, staircase=a.mean(), staircase_lo=_ci(bs[:, 0])[0], staircase_hi=_ci(bs[:, 0])[1],
                         daves=b.mean(), daves_lo=_ci(bs[:, 1])[0], daves_hi=_ci(bs[:, 1])[1],
                         diff=diff.mean(), diff_lo=_ci(bs[:, 2])[0], diff_hi=_ci(bs[:, 2])[1],
                         wilcoxon_p=stats.wilcoxon(a, b).pvalue, cohen_dz=diff.mean() / diff.std(ddof=1)))
    y = S.label.to_numpy()
    sa, sb = -S.est_ms.to_numpy(), -G.est_ms.to_numpy()
    d = []
    for i in idx[: n_boot // 2]:
        if y[i].min() == y[i].max():
            continue
        d.append((roc(y[i], sa[i])[2], roc(y[i], sb[i])[2]))
    d = np.array(d)
    dd = d[:, 1] - d[:, 0]
    auc_a, auc_b = roc(y, sa)[2], roc(y, sb)[2]
    rows.append(dict(metric="auc", staircase=auc_a, staircase_lo=_ci(d[:, 0])[0], staircase_hi=_ci(d[:, 0])[1],
                     daves=auc_b, daves_lo=_ci(d[:, 1])[0], daves_hi=_ci(d[:, 1])[1],
                     diff=auc_b - auc_a, diff_lo=_ci(dd)[0], diff_hi=_ci(dd)[1],
                     wilcoxon_p=2 * min((dd <= 0).mean(), (dd >= 0).mean())))  # bootstrap p, not Wilcoxon
    rows.append(dict(metric="sens_at_90_spec", staircase=sens_at_spec(y, sa), daves=sens_at_spec(y, sb)))
    return pd.DataFrame(rows)


def agreement_table(S, G, n_boot=2000, seed=7):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(S), (n_boot, len(S)))
    rows = []
    for name, g in (("Fixed staircase", S), ("DAVES", G)):
        e = (g.est_ms - g.true_ms_clipped).to_numpy()
        bb = np.array([e[i].mean() for i in idx])
        r = stats.linregress(g.true_ms_clipped, e)
        rows.append(dict(method=name, bias=e.mean(), bias_lo=_ci(bb)[0], bias_hi=_ci(bb)[1],
                         loa_low=e.mean() - 1.96 * e.std(ddof=1), loa_high=e.mean() + 1.96 * e.std(ddof=1),
                         loa_width=3.92 * e.std(ddof=1),
                         pearson_r=float(np.corrcoef(g.est_ms, g.true_ms_clipped)[0, 1]),
                         slope_diff_on_truth=r.slope, slope_p=r.pvalue))
    return pd.DataFrame(rows)


def severity_table(S, G, edges=STRATA_EDGES):
    q = pd.cut(S.true_ms_clipped, edges, labels=False)
    rows = []
    for k in range(len(edges) - 1):
        m = (q == k).to_numpy()
        if not m.any():
            continue
        rows.append(dict(stratum=k + 1, lo=S.true_ms_clipped[m].min(), hi=S.true_ms_clipped[m].max(), n=int(m.sum()),
                         bias_staircase=(S.est_ms - S.true_ms_clipped)[m].mean(),
                         bias_daves=(G.est_ms - G.true_ms_clipped)[m].mean(),
                         rmse_staircase=S.point_rmse[m].mean(), rmse_daves=G.point_rmse[m].mean()))
    return pd.DataFrame(rows)


def split_methods(df):
    S = df[df.method == "Fixed staircase"].reset_index(drop=True)
    G = df[df.method == "GA-BAT"].reset_index(drop=True)
    assert (S.patient == G.patient).all() and (S.eye == G.eye).all(), "methods must be paired by eye"
    return S, G


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    S, G = split_methods(pd.read_csv(os.path.join(a.outdir, "replay_eyes.csv")))
    t1, t2, t3 = paired_table(S, G, a.boot), agreement_table(S, G, a.boot), severity_table(S, G)
    t1.to_csv(os.path.join(a.outdir, "technical_stats.csv"), index=False)
    t2.to_csv(os.path.join(a.outdir, "agreement.csv"), index=False)
    t3.to_csv(os.path.join(a.outdir, "severity_strata.csv"), index=False)
    pd.set_option("display.width", 200)
    for t in (t1, t2, t3):
        print(t.round(3).to_string(index=False), "\n")


if __name__ == "__main__":
    main()
