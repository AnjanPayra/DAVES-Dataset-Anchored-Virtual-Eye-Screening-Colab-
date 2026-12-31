#!/usr/bin/env python3
"""
Headset-free replay test of the visual-field module on the open UWHVF dataset
(28,943 Humphrey 24-2 fields; Montesano et al., Transl Vis Sci Technol 2022).

Each real Humphrey field is used as the "ground truth" of a virtual observer. The virtual
observer is then tested with GA-BAT (Bayesian, gaze-gated) and with a fixed staircase,
exactly as a headset session would run, and the estimates are compared with the truth.
No headset and no participants are needed.

What this does and does not show
  * It tests the ALGORITHM against realistic field patterns (healthy and damaged).
  * It does NOT test the headset: display range, optics, eye-tracker error and patient
    behaviour are only represented by the assumptions below.
  * The dataset has no diagnosis. "Abnormal" here is a PROXY label from the Humphrey mean total
    deviation (MTD), not a clinical diagnosis.

Assumptions (command-line options):
  --ceiling-db   headset cannot present stimuli dimmer than this contrast; sensitivities above it
                 are clipped. A real HFA reaches about 35 to 40 dB, a headset much less.
  --abnormal-mtd eyes with MTD <= this (dB) are the "abnormal" class
  --normal-mtd   eyes with MTD >  this (dB) are the "normal" class; eyes in between are skipped

Usage:
    python -m daves.replay_uwhvf --per-class 100 --seed 1 --outdir results
"""
import argparse
import json
import os
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from daves.simulate import TESTS, Bayes, Stair, make_tables, run_item

URL = "https://raw.githubusercontent.com/uw-biomedical-ml/uwhvf/master/alldata.json"
GREY, ACCENT = "#9a9a9a", "#2f6fdb"
METHODS = ("Fixed staircase", "GA-BAT")


def load_first_visits(path):
    """Return a DataFrame with one row per eye (its first test): sens (54 dB), mtd, ms, age."""
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        print(f"Downloading UWHVF to {path} (about 53 MB)...")
        urllib.request.urlretrieve(URL, path)
    with open(path) as f:
        d = json.load(f)

    rows = []
    for pid, e in d["data"].items():
        for side in ("R", "L"):
            tests = e.get(side, [])
            if not tests:
                continue
            r = tests[0]
            hv = np.asarray(r["hvf_seq"], dtype=float)
            td = np.asarray(r["td_seq"], dtype=float)
            if hv.shape != (54,) or td.shape != (54,) or not np.isfinite(hv).all() or not np.isfinite(td).all():
                continue
            if hv.min() < 0 or hv.max() > 45:
                continue
            rows.append(dict(patient=pid, eye=side, age=r["age"], sens=hv, mtd=float(td.mean()), ms=float(hv.mean())))
    return pd.DataFrame(rows)


def roc(y, score):
    """y = 1 for abnormal, score higher = more abnormal. Returns fpr, tpr, auc (Mann-Whitney)."""
    y = np.asarray(y)
    score = np.asarray(score)
    order = np.argsort(-score)
    y_s = y[order]
    tpr = np.concatenate([[0], np.cumsum(y_s) / y.sum()])
    fpr = np.concatenate([[0], np.cumsum(1 - y_s) / (1 - y).sum()])
    auc = float(np.trapezoid(tpr, fpr))
    return fpr, tpr, auc


def sens_at_spec(y, score, spec=0.90):
    normals = np.asarray(score)[np.asarray(y) == 0]
    thr = np.quantile(normals, spec)
    return float((np.asarray(score)[np.asarray(y) == 1] > thr).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/alldata.json")
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ceiling-db", type=float, default=19.0)
    ap.add_argument("--abnormal-mtd", type=float, default=-3.0)
    ap.add_argument("--normal-mtd", type=float, default=-2.0)
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    df = load_first_visits(args.data)
    print(f"{len(df)} eyes with a valid first field. MTD median {df.mtd.median():.2f} dB, "
          f"{(df.mtd <= args.abnormal_mtd).mean() * 100:.0f}% at or below {args.abnormal_mtd} dB")

    rng = np.random.default_rng(args.seed)
    abn = df[df.mtd <= args.abnormal_mtd]
    nor = df[df.mtd > args.normal_mtd]
    n = min(args.per_class, len(abn), len(nor))
    sample = pd.concat([abn.sample(n, random_state=args.seed).assign(label=1),
                        nor.sample(n, random_state=args.seed).assign(label=0)]).reset_index(drop=True)

    cfg = TESTS["field"]
    tables = make_tables(cfg)
    floor_db = 1.0
    out = []
    for i, row in sample.iterrows():
        truth_db = np.clip(row.sens, floor_db, args.ceiling_db)
        theta = -truth_db / 10.0                      # strength units (higher = easier)
        beta_true = cfg["beta"] * rng.uniform(0.75, 1.25)
        for method in METHODS:
            est_db, presented = [], 0
            for th in theta:
                est = Bayes(cfg, tables) if method == "GA-BAT" else Stair(cfg, tables)
                presented += run_item(est, th, beta_true, cfg, rng, gaze_gate=(method == "GA-BAT"))
                est_db.append(-10.0 * est.estimate)
            est_db = np.asarray(est_db)
            out.append(dict(patient=row.patient, eye=row.eye, label=row.label, method=method,
                            true_ms_hfa=row.ms, true_ms_clipped=truth_db.mean(), est_ms=est_db.mean(),
                            point_rmse=float(np.sqrt(((est_db - truth_db) ** 2).mean())),
                            n_trials=presented,
                            duration_s=float(rng.normal(cfg["sec"], 0.3, presented).clip(0.8).sum())))
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(sample)} eyes done")

    res = pd.DataFrame(out)
    res.to_csv(os.path.join(args.outdir, "replay_eyes.csv"), index=False)

    # ---- summary table ----
    summary = []
    curves = {}
    for method, g in res.groupby("method"):
        d = g.est_ms - g.true_ms_clipped
        fpr, tpr, auc = roc(g.label, -g.est_ms)
        curves[method] = (fpr, tpr)
        summary.append(dict(method=method, eyes=len(g), bias_db=d.mean(), loa_halfwidth_db=1.96 * d.std(ddof=1),
                            point_rmse_db=g.point_rmse.mean(), mean_trials=g.n_trials.mean(),
                            mean_duration_s=g.duration_s.mean(), auc_abnormal=auc,
                            sens_at_90_spec=sens_at_spec(g.label, -g.est_ms)))
    ref = res[res.method == "GA-BAT"]
    _, _, auc_clip = roc(ref.label, -ref.true_ms_clipped)
    _, _, auc_full = roc(ref.label, -ref.true_ms_hfa)
    summary = pd.DataFrame(summary)
    summary.to_csv(os.path.join(args.outdir, "replay_summary.csv"), index=False)

    pd.set_option("display.width", 160)
    print("\nReplay summary (virtual observers built from real Humphrey fields)\n", summary.round(3).to_string(index=False))
    print(f"\nUpper bounds for the same eyes: AUC with the clipped true mean sensitivity = {auc_clip:.3f}, "
          f"with the full-range Humphrey mean sensitivity = {auc_full:.3f}")

    # ---- figure ----
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    for method, color in zip(METHODS, (GREY, ACCENT)):
        g = res[res.method == method]
        ax[0].scatter(g.true_ms_clipped, g.est_ms, s=12, alpha=0.7, color=color, label=method)
        ax[1].plot(*curves[method], color=color, label=f"{method} (AUC {summary.set_index('method').loc[method, 'auc_abnormal']:.2f})")
    lim = [res.true_ms_clipped.min() - 0.5, res.true_ms_clipped.max() + 0.5]
    ax[0].plot(lim, lim, "k--", lw=0.8)
    ax[0].set_xlabel("True mean sensitivity, clipped to headset range (dB)")
    ax[0].set_ylabel("Estimated mean sensitivity (dB)")
    ax[0].legend(frameon=False)
    ax[1].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[1].set_xlabel("1 - specificity")
    ax[1].set_ylabel("Sensitivity")
    ax[1].legend(frameon=False, loc="lower right")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(args.outdir, "replay_figure.png"), dpi=200)
    print(f"\nSaved to {args.outdir}/")


if __name__ == "__main__":
    main()
