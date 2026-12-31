#!/usr/bin/env python3
"""
Extra figures that explain the outputs of the replay (Sections 7.6.1 and 8 of the paper).

  o1_est_vs_true.png      estimated against true mean sensitivity, one dot per eye
  o2_bland_altman.png     Bland-Altman plots of the same
  o3_location_maps.png    signed error and RMSE at each of the 54 locations, staircase vs DAVES
  o4_paired_time.png      per-eye error change (paired lines) and cumulative distribution of test time
  o5_outcomes.png         what each strategy does to 100 abnormal and 100 normal eyes at 90% specificity
  o6_scorecard.png        rank scorecard of all strategies on seven measures
  o7_evidence_ladder.png  which validation steps are done and which are not
Reads results/benchmark_eyes.csv and benchmark_summary.csv (daves.benchmark, daves.benchmark_stats); re-runs the 200 eyes
for staircase and DAVES to get per-location errors (about 10 s).

Usage:
    python -m daves.output_figures --data data/alldata.json --outdir results
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from daves.benchmark import METHODS, _run
from daves.layout import POS
from daves.replay_uwhvf import load_first_visits

BLUE, GREY, ORANGE, GREEN, RED = "#2f6fdb", "#9a9a9a", "#d9822b", "#2a9d5c", "#c0392b"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
EST = [m for m in METHODS if m != "Suprathreshold"]


def grid(ax, vals, title, vmin, vmax, cmap):
    sc = ax.scatter(POS[:, 1], -POS[:, 0], c=vals, s=330, marker="s", cmap=cmap, vmin=vmin, vmax=vmax, edgecolor="white")
    for (r, c), v in zip(POS, vals):
        rgb = sc.cmap(sc.norm(v))[:3]
        ax.text(c, -r, f"{v:.1f}", ha="center", va="center", fontsize=5.6, color="white" if sum(rgb) < 1.5 else "black")
    ax.set_title(title, fontsize=8.5); ax.set_aspect("equal"); ax.set_xlim(-0.8, 8.8); ax.set_ylim(-7.8, 0.8); ax.axis("off")
    return sc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/alldata.json")
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    B = pd.read_csv(os.path.join(a.outdir, "benchmark_eyes.csv")); B0 = B[B.rep == 0]
    S = pd.read_csv(os.path.join(a.outdir, "benchmark_summary.csv")).set_index("method")

    # re-run the same eyes for per-location output (same seeds as benchmark.py, rep 0)
    df = load_first_visits(a.data)
    abn, nor = df[df.mtd <= -3.0], df[df.mtd > -2.0]
    sample = pd.concat([abn.sample(a.per_class, random_state=a.seed).assign(label=1),
                        nor.sample(a.per_class, random_state=a.seed).assign(label=0)]).reset_index(drop=True)
    pts = {}
    for m in ("Staircase 1-1", "DAVES"):
        E, T = [], []
        for i, r in sample.iterrows():
            _, est, truth = _run((i, r.sens, int(r.label), m, 0, a.seed)); E.append(est); T.append(truth)
        pts[m] = (np.array(E), np.array(T))
    g = lambda m, c: B0[B0.method == m].sort_values("eye")[c].to_numpy()
    y = g("DAVES", "label")
    # sanity: re-run equals the stored benchmark
    chk = np.abs(pts["DAVES"][0].mean(1) - g("DAVES", "est_ms")).max()
    assert chk < 1e-6, f"re-run differs from benchmark_eyes.csv ({chk})"

    # ---- O1 and O2 ----
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 4.2), sharex=True, sharey=True)
    fig2, ax2 = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    for k, (m, col) in enumerate((("Staircase 1-1", GREY), ("DAVES", BLUE))):
        t, e = g(m, "true_ms"), g(m, "est_ms")
        ax[k].scatter(t[y == 0], e[y == 0], s=14, color=GREEN, alpha=0.75, label="normal")
        ax[k].scatter(t[y == 1], e[y == 1], s=14, color=ORANGE, alpha=0.75, label="abnormal")
        ax[k].plot([0, 19], [0, 19], "k--", lw=0.8)
        ax[k].set(title=f"{m}: bias {np.mean(e - t):+.2f} dB", xlabel="True mean sensitivity (dB, clipped at 19)", xlim=(0, 19.5), ylim=(0, 19.5))
        d, mn = e - t, (e + t) / 2
        ax2[k].scatter(mn[y == 0], d[y == 0], s=14, color=GREEN, alpha=0.75); ax2[k].scatter(mn[y == 1], d[y == 1], s=14, color=ORANGE, alpha=0.75)
        ax2[k].axhline(d.mean(), color="k"); ax2[k].axhline(d.mean() + 1.96 * d.std(ddof=1), color="k", ls="--"); ax2[k].axhline(d.mean() - 1.96 * d.std(ddof=1), color="k", ls="--")
        ax2[k].set(title=f"{m}: bias {d.mean():+.2f}, limits {d.mean() - 1.96 * d.std(ddof=1):+.2f} to {d.mean() + 1.96 * d.std(ddof=1):+.2f} dB", xlabel="Mean of true and estimated (dB)")
    ax[0].set_ylabel("Estimated mean sensitivity (dB)"); ax[0].legend(frameon=False, loc="upper left")
    ax2[0].set_ylabel("Estimate minus truth (dB)")
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "o1_est_vs_true.png"), dpi=200); plt.close(fig)
    fig2.tight_layout(); fig2.savefig(os.path.join(a.outdir, "o2_bland_altman.png"), dpi=200); plt.close(fig2)

    # ---- O3 location maps ----
    out = {}
    for m, (E, T) in pts.items():
        out[m] = ((E - T).mean(0), np.sqrt(((E - T) ** 2).mean(0)))
    fig, ax = plt.subplots(1, 4, figsize=(12.5, 3.3))
    grid(ax[0], out["Staircase 1-1"][0], "Staircase: mean error (dB)", -6, 6, "RdBu_r")
    grid(ax[1], out["DAVES"][0], "DAVES: mean error (dB)", -6, 6, "RdBu_r")
    grid(ax[2], out["Staircase 1-1"][1], "Staircase: RMSE (dB)", 0, 8, "magma_r")
    grid(ax[3], out["DAVES"][1], "DAVES: RMSE (dB)", 0, 8, "magma_r")
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "o3_location_maps.png"), dpi=200); plt.close(fig)
    pd.DataFrame({"pt": range(54), "stair_bias": out["Staircase 1-1"][0], "daves_bias": out["DAVES"][0],
                  "stair_rmse": out["Staircase 1-1"][1], "daves_rmse": out["DAVES"][1]}).to_csv(os.path.join(a.outdir, "location_errors.csv"), index=False)

    # ---- O4 paired change and time ECDF ----
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
    rs, rd = g("Staircase 1-1", "point_rmse"), g("DAVES", "point_rmse")
    for i in range(len(rs)):
        ax[0].plot([0, 1], [rs[i], rd[i]], color=ORANGE if y[i] else GREEN, alpha=0.25, lw=0.8)
    ax[0].plot([0, 1], [rs.mean(), rd.mean()], color="k", lw=2.5)
    ax[0].set(xticks=[0, 1], xticklabels=["Staircase", "DAVES"], ylabel="Per-eye point RMSE (dB)", xlim=(-0.2, 1.2),
              title=f"{np.mean(rd < rs) * 100:.0f}% of the 200 eyes have lower error with DAVES")
    for m, col in (("Staircase 1-1", GREY), ("Full threshold 4-2", "#c9a227"), ("ZEST", ORANGE), ("DAVES", BLUE), ("DAVES + C1", "#123f9c")):
        t = np.sort(g(m, "duration_s")) / 60
        ax[1].step(t, np.arange(1, len(t) + 1) / len(t), color=col, lw=2 if "DAVES" in m else 1.3, label=m)
    ax[1].set(xlabel="Test time per eye (minutes, 1.8 s per presentation)", ylabel="Share of eyes finished", title="How long do tests take?")
    ax[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "o4_paired_time.png"), dpi=200); plt.close(fig)

    # ---- O5 outcomes at 90% specificity ----
    rows = []
    for m in EST:
        s = -g(m, "est_ms"); thr = np.quantile(s[y == 0], 0.90)
        flag = s > thr
        rows.append((m, int(flag[y == 1].sum()), int((~flag[y == 1]).sum()), int((~flag[y == 0]).sum()), int(flag[y == 0].sum())))
    O = pd.DataFrame(rows, columns=["method", "caught", "missed", "cleared", "false_alarm"]); O.to_csv(os.path.join(a.outdir, "outcomes_90spec.csv"), index=False)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True)
    yy = np.arange(len(EST))[::-1]
    ax[0].barh(yy, O.caught, color=ORANGE, label="caught"); ax[0].barh(yy, O.missed, left=O.caught, color="#e7e7e7", label="missed")
    ax[1].barh(yy, O.cleared, color=GREEN, label="correctly cleared"); ax[1].barh(yy, O.false_alarm, left=O.cleared, color=RED, alpha=0.7, label="false alarm")
    for k, r in O.iterrows():
        ax[0].text(r.caught - 1.5, yy[k], str(r.caught), ha="right", va="center", color="white", fontsize=8, fontweight="bold")
        ax[1].text(r.cleared - 1.5, yy[k], str(r.cleared), ha="right", va="center", color="white", fontsize=8, fontweight="bold")
    ax[0].set_yticks(yy); ax[0].set_yticklabels(EST); ax[0].set(title="100 abnormal eyes", xlim=(0, 100), xlabel="Eyes"); ax[1].set(title="100 normal eyes", xlim=(0, 100), xlabel="Eyes")
    ax[0].legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, -0.38), ncol=2); ax[1].legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, -0.38), ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "o5_outcomes.png"), dpi=200); plt.close(fig)

    # ---- O6 scorecard ----
    mets = [("point_rmse", "Point RMSE (dB)", True), ("mean_trials", "Presentations", True), ("repeatability_coef", "Repeatability coef. (dB)", True),
            ("loa_halfwidth", "Limits of agreement (\u00b1dB)", True), ("auc", "AUC", False), ("sens_at_95_spec", "Sens. at 95% spec.", False), ("avg_precision", "Average precision", False)]
    names = list(S.index)
    M = np.full((len(names), len(mets)), np.nan); R = np.full_like(M, np.nan)
    for j, (c, _, low) in enumerate(mets):
        v = S[c].to_numpy(float)
        ok = ~np.isnan(v)
        rk = pd.Series(v[ok]).rank(ascending=low, method="min").to_numpy()
        M[ok, j] = v[ok]; R[ok, j] = rk
    fig, ax = plt.subplots(figsize=(10, 3.9))
    im = ax.imshow(np.where(np.isnan(R), np.nan, R), cmap="RdYlGn_r", vmin=1, vmax=7, aspect="auto")
    for i in range(len(names)):
        for j in range(len(mets)):
            ax.text(j, i, "n/a" if np.isnan(M[i, j]) else (f"{M[i, j]:.0f}" if mets[j][0] == "mean_trials" else f"{M[i, j]:.2f}" if mets[j][0] in ("point_rmse", "repeatability_coef", "loa_halfwidth") else f"{M[i, j]:.3f}" if mets[j][0] == "auc" else f"{M[i, j]:.2f}"),
                    ha="center", va="center", fontsize=8.5, color=("white" if (not np.isnan(R[i, j]) and (R[i, j] <= 1 or R[i, j] >= 7)) else "black"))
    ax.set_xticks(range(len(mets))); ax.set_xticklabels([m[1] for m in mets], rotation=20, ha="right"); ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "o6_scorecard.png"), dpi=200); plt.close(fig)
    pd.DataFrame(R, index=names, columns=[m[0] for m in mets]).to_csv(os.path.join(a.outdir, "scorecard_ranks.csv"))

    # ---- O7 evidence ladder ----
    steps = [("Algorithm replayed on 200 real visual fields", "done", "Sections 7.2 to 7.8"),
             ("Checked on a second, held-out sample of eyes", "done", "Section 7.7 (C1 to C3)"),
             ("Gaze and physiology features on synthetic signals", "partial", "Table 8, synthetic"),
             ("Public eye-tracking and physiology datasets analysed", "todo", "not run yet"),
             ("Headset display range and eye-tracker error measured", "todo", "Needs hardware"),
             ("Healthy volunteers tested with a headset", "todo", "Needs ethics approval"),
             ("Patients tested against a Humphrey perimeter", "todo", "Needs clinical partner"),
             ("Screening use in a community setting", "todo", "Section 8.8 is prospective")]
    colr = {"done": GREEN, "partial": "#e0b030", "todo": "#d0d0d0"}
    fig, ax = plt.subplots(figsize=(9.5, 4.6)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, len(steps) + 0.4)
    for i, (txt, st, note) in enumerate(steps):
        yb = len(steps) - 1 - i
        ax.add_patch(FancyBboxPatch((0.2 + i * 0.28, yb + 0.1), 7.4 - i * 0.28 + 0.8, 0.7, boxstyle="round,pad=0.02,rounding_size=0.12", fc=colr[st], ec="none", alpha=0.9 if st != "todo" else 0.6))
        ax.text(0.4 + i * 0.28, yb + 0.45, txt, va="center", fontsize=8.8, fontweight="bold" if st != "todo" else "normal")
        ax.text(9.8, yb + 0.45, note, va="center", ha="right", fontsize=8, color="#444")
    ax.text(0.2, len(steps) + 0.15, "Evidence so far, from replay on real data (top) to real-world use (bottom)", fontsize=9, fontweight="bold")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in colr.values()], labels=["done", "partly done", "not done"], frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0.0, -0.08), ncol=3)
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "o7_evidence_ladder.png"), dpi=200); plt.close(fig)
    print(O.to_string(index=False)); print("Saved to", a.outdir)


if __name__ == "__main__":
    main()
