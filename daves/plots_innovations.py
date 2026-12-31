#!/usr/bin/env python3
"""Figures 12-14: spatial prior (C1), early stopping (C2), uncertainty calibration (C3). Reads <outdir>/*.csv from innovation_stats."""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GREY, ACCENT = "#9a9a9a", "#2f6fdb"


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def fig12(c1, outdir):
    t = c1.set_index("metric")
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.4))
    for a, m, lab in ((ax[0], "point_rmse_db", "Point-wise RMSE (dB)"), (ax[1], "trials_per_eye", "Trials per eye")):
        vals = [t.loc[m, "base"], t.loc[m, "spatial"]]
        err = [[t.loc[m, "base"] - t.loc[m, "base_lo"], t.loc[m, "spatial"] - t.loc[m, "spatial_lo"]],
               [t.loc[m, "base_hi"] - t.loc[m, "base"], t.loc[m, "spatial_hi"] - t.loc[m, "spatial"]]]
        b = a.bar(["Wide prior", "Spatial prior"], vals, color=[GREY, ACCENT], yerr=err, capsize=4, width=0.55)
        for r, v in zip(b, vals):
            a.text(r.get_x() + r.get_width() / 2, v * 0.5, f"{v:.2f}" if v < 10 else f"{v:.0f}", ha="center", color="white", fontsize=10)
        a.set_ylabel(lab); clean(a)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig12_spatial_prior.png"), dpi=200); plt.close(fig)


def fig13(curve_s, seq, outdir):
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.6))
    ax[0].plot(curve_s.mean_time_s, curve_s.auc, "o-", color=ACCENT)
    for r in curve_s.itertuples():
        ax[0].annotate(f"{r.points}", (r.mean_time_s, r.auc), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax[0].set_xlabel("Mean test time (s); labels = points tested"); ax[0].set_ylabel("AUC (abnormal vs normal)")
    ax[0].set_ylim(0.7, 0.92); clean(ax[0])
    full = seq.iloc[0]
    pts = [("Full test", full.full_time_s, full.sens_full)]
    for r in seq.itertuples():
        if "k0=12" in r.rule:
            continue
        pts.append((f"{r.rule}, z={r.z:g}", r.mean_time_s, r.sens))
    for name, x, y in pts:
        ax[1].scatter(x, y, color=GREY if name == "Full test" else ACCENT, s=36)
        ax[1].annotate(name, (x, y), textcoords="offset points", xytext=(5, -3), fontsize=7)
    ax[1].set_xlabel("Mean test time (s)"); ax[1].set_ylabel("Sensitivity at about 90% specificity")
    ax[1].set_xlim(100, 760); clean(ax[1])
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig13_early_stop.png"), dpi=200); plt.close(fig)


def fig14(cal, conf, outdir):
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    labs = ["Posterior SE\n(95% nominal)", "Conformal\n(95% nominal)", "Conformal\n(90% nominal)"]
    vals = [cal.actual_coverage.iloc[0], conf.coverage.iloc[0 + 1], conf.coverage.iloc[0]]
    b = ax.bar(labs, vals, color=[GREY, ACCENT, ACCENT], width=0.55)
    for r, v in zip(b, vals):
        ax.text(r.get_x() + r.get_width() / 2, v + 0.02, f"{v:.1%}", ha="center", fontsize=9)
    ax.axhline(0.95, color="k", lw=0.7, ls="--"); ax.axhline(0.90, color="k", lw=0.5, ls=":")
    ax.set_ylabel("Actual coverage of eye-level mean sensitivity"); ax.set_ylim(0, 1.1); clean(ax)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig14_calibration.png"), dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", default="results")
    a = ap.parse_args()
    r = lambda n: pd.read_csv(os.path.join(a.outdir, n))
    fig12(r("c1_paired.csv"), a.outdir)
    fig13(r("c2_curve_spatial.csv"), r("c2_sequential.csv"), a.outdir)
    fig14(r("c3_calibration.csv"), r("c3_conformal.csv"), a.outdir)
    print("Saved fig12 to fig14 in", a.outdir)


if __name__ == "__main__":
    main()
