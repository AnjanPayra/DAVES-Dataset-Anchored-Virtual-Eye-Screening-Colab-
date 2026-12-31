#!/usr/bin/env python3
"""
Figures that describe the datasets and their nature (Section 4 of the paper).

  ds1_funnel.png        how 28,943 fields become the 200 analysed eyes
  ds2_distributions.png MTD distribution with class bands, age by class, follow-up length per eye
  ds3_field_maps.png    mean sensitivity and share at the 19 dB display ceiling, per location, normal vs abnormal
  ds4_structure.png     sensitivity histogram (all points) and correlation between locations against distance
  ds5_landscape.png     participants per open dataset listed in Table 2 (reported sizes only)
Also writes dataset_stats.csv (every number quoted in the text).

Usage:
    python -m daves.dataset_figures --data data/alldata.json --outdir results
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from daves.layout import POS, grid_dist
from daves.replay_uwhvf import load_first_visits

BLUE, GREY, ORANGE, GREEN = "#2f6fdb", "#9a9a9a", "#d9822b", "#2a9d5c"
CEIL = 19.0
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
BLIND = [i for i, (r, c) in enumerate(POS) if c == 7 and r in (3, 4)]


def heat(ax, vals, title, vmin, vmax, cmap, fmt="{:.0f}"):
    sc = ax.scatter(POS[:, 1], -POS[:, 0], c=vals, s=430, marker="s", cmap=cmap, vmin=vmin, vmax=vmax, edgecolor="white")
    for (r, c), v in zip(POS, vals):
        dark = sc.cmap(sc.norm(v))[:3]
        ax.text(c, -r, fmt.format(v), ha="center", va="center", fontsize=6.3, color="white" if sum(dark) < 1.6 else "black")
    ax.set_title(title, fontsize=9); ax.set_aspect("equal"); ax.set_xlim(-0.8, 8.8); ax.set_ylim(-7.8, 0.8); ax.axis("off")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/alldata.json")
    ap.add_argument("--outdir", default="results")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    raw = json.load(open(a.data))
    n_fields = n_eyes = 0; visits = []; years = []
    for pid, e in raw["data"].items():
        for s in ("R", "L"):
            t = e.get(s, [])
            n_fields += len(t)
            if t:
                n_eyes += 1; visits.append(len(t))
    df = load_first_visits(a.data)
    S = np.stack(df.sens.to_numpy())
    abn, nor = df.mtd <= -3.0, df.mtd > -2.0
    mid = ~(abn | nor)
    st = dict(patients=len(raw["data"]), fields=n_fields, eyes_with_field=n_eyes, valid_first_visit=len(df),
              abnormal=int(abn.sum()), normal=int(nor.sum()), in_between=int(mid.sum()), analysed=200,
              median_follow_up_fields=float(np.median(visits)), max_follow_up_fields=int(max(visits)),
              share_single_field_eyes=float(np.mean(np.array(visits) == 1)), age_median=float(df.age.median()), age_median_abnormal=float(df.age[abn].median()), age_median_normal=float(df.age[nor].median()), share_readings_blind_0_1dB=float((S <= 1).mean()),
              mtd_median=float(df.mtd.median()))

    # ---- DS1: funnel ----
    stages = [("Fields in UWHVF", n_fields), ("Eyes with at least one field", n_eyes), ("Valid first visit (54 finite values, 0-45 dB)", len(df)),
              ("Abnormal (MTD \u2264 -3 dB) or normal (MTD > -2 dB)", int(abn.sum() + nor.sum())), ("Analysed in the headline run", 200)]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    for i, (lab, n) in enumerate(stages):
        w = max(n / n_fields, 0.012)
        ax.barh(-i, w, color=BLUE if i < 4 else GREEN, alpha=0.85, height=0.62)
        ax.text(w + 0.012, -i, f"{n:,}", va="center", fontsize=9, fontweight="bold")
        ax.text(0.0, -i + 0.42, lab, va="bottom", fontsize=8.5)
    ax.text(0.42, -2.05, f"Left out: {int(mid.sum()):,} eyes with MTD between -3 and -2 dB\nand {n_eyes - len(df):,} eyes whose first field is invalid", fontsize=7.5, color="#555")
    ax.set_xlim(0, 1.15); ax.set_ylim(-4.1, 0.9); ax.axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "ds1_funnel.png"), dpi=200); plt.close(fig)

    # ---- DS2: distributions ----
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.3))
    bins = np.arange(-32, 4.1, 1.0)
    ax[0].axvspan(-33, -3, color=ORANGE, alpha=0.15); ax[0].axvspan(-2, 5, color=GREEN, alpha=0.15)
    ax[0].hist(df.mtd, bins=bins, color=GREY)
    ax[0].set(xlim=(-32, 4), xlabel="Mean total deviation, first visit (dB)", ylabel="Eyes", title="How damaged are the eyes?")
    ax[0].text(-30, ax[0].get_ylim()[1] * 0.9, f"abnormal\n{int(abn.sum()):,}", color=ORANGE, fontsize=8.5, va="top")
    ax[0].text(-1.6, ax[0].get_ylim()[1] * 0.62, f"normal\n{int(nor.sum()):,}", color="#1c7a44", fontsize=8.5, va="top")
    ab = np.arange(10, 100, 3)
    ax[1].hist([df.age[nor], df.age[abn]], bins=ab, color=[GREEN, ORANGE], label=["normal", "abnormal"], stacked=False, alpha=0.8)
    ax[1].set(xlabel="Age at first visit (years)", ylabel="Eyes", title="Who was tested?"); ax[1].legend(frameon=False)
    vc = pd.Series(visits).clip(upper=12).value_counts().sort_index()
    ax[2].bar(vc.index, vc.values, color=BLUE)
    ax[2].set(xlabel="Fields per eye (12 = 12 or more)", ylabel="Eyes", title="Follow-up: only the first field is used here")
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "ds2_distributions.png"), dpi=200); plt.close(fig)

    # ---- DS3: maps ----
    mean_n, mean_a = S[nor.to_numpy()].mean(0), S[abn.to_numpy()].mean(0)
    ceil_n, ceil_a = (S[nor.to_numpy()] > CEIL).mean(0) * 100, (S[abn.to_numpy()] > CEIL).mean(0) * 100
    fig, ax = plt.subplots(1, 4, figsize=(11.5, 3.2))
    heat(ax[0], mean_n, "Normal eyes: mean sensitivity (dB)", 0, 34, "viridis")
    heat(ax[1], mean_a, "Abnormal eyes: mean sensitivity (dB)", 0, 34, "viridis")
    heat(ax[2], ceil_n, "Normal: % of fields above 19 dB", 0, 100, "Blues")
    heat(ax[3], ceil_a, "Abnormal: % of fields above 19 dB", 0, 100, "Blues")
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "ds3_field_maps.png"), dpi=200); plt.close(fig)
    st.update(normal_share_above_ceiling=float((S[nor.to_numpy()] > CEIL).mean()), abnormal_share_above_ceiling=float((S[abn.to_numpy()] > CEIL).mean()),
              blind_spot_mean=float(S[:, BLIND].mean()))

    # ---- DS4: structure ----
    keep = [i for i in range(54) if i not in BLIND]
    Sk = S[:, keep]; C = np.corrcoef(Sk.T)
    dist = np.array([[grid_dist(keep[i], keep[j]) for j in range(len(keep))] for i in range(len(keep))])
    ds = np.arange(1, 8)
    r_by_d = [C[(dist == d) & ~np.eye(len(keep), dtype=bool)].mean() for d in ds]
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4))
    ax[0].hist(S.ravel(), bins=np.arange(0, 41, 1), color=GREY)
    ax[0].axvline(CEIL, color=ORANGE, ls="--"); ax[0].text(CEIL - 0.6, ax[0].get_ylim()[1] * 0.85, "19 dB display\nceiling used here", color=ORANGE, fontsize=8, ha="right")
    ax[0].set(xlabel="Sensitivity at one location (dB)", ylabel="Location readings", title="Most readings are high; a few are near blind")
    ax[1].plot(ds * 6, r_by_d, "o-", color=BLUE)
    ax[1].set(xlabel="Distance between two locations (degrees)", ylabel="Average correlation across eyes", ylim=(0, 1), title="Neighbouring locations move together")
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "ds4_structure.png"), dpi=200); plt.close(fig)
    st.update(corr_dist_6deg=float(r_by_d[0]), corr_dist_12deg=float(r_by_d[1]), corr_dist_36deg=float(r_by_d[5]))

    # ---- DS5: landscape (sizes as reported in Table 2) ----
    rows = [("UWHVF (visual fields)", 3871, "perimetry", True), ("Indiana University perimetry", 506, "perimetry", False),
            ("GazeBaseVR (eye tracking)", 407, "eye movement", False), ("PVEye (near-eye images)", 104, "eye images", False),
            ("VRWalking (gaze + physiology)", 39, "physiology", False), ("Through the Eyes of Emotion", 26, "eye movement", False),
            ("Head and eye movement dataset", 25, "eye movement", False)]
    colr = {"perimetry": BLUE, "eye movement": GREEN, "eye images": ORANGE, "physiology": "#8e5ea2"}
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    for i, (n, v, m, used) in enumerate(rows):
        ax.barh(-i, v, color=colr[m], alpha=0.9 if used else 0.55, edgecolor="black" if used else "none")
        ax.text(v * 1.08, -i, f"{v:,}" + ("  (used in this paper)" if used else ""), va="center", fontsize=8.5)
    ax.set_yticks([-i for i in range(len(rows))]); ax.set_yticklabels([r[0] for r in rows]); ax.set_xscale("log"); ax.set_xlim(10, 30000)
    ax.set_xlabel("Participants (log scale; sizes as listed in Table 2)")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.7) for c in colr.values()], labels=list(colr), frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "ds5_landscape.png"), dpi=200); plt.close(fig)
    pd.DataFrame([st]).T.rename(columns={0: "value"}).to_csv(os.path.join(a.outdir, "dataset_stats.csv"))
    print(pd.DataFrame([st]).T.to_string())


if __name__ == "__main__":
    main()
