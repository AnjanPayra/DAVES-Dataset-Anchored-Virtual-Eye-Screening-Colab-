#!/usr/bin/env python3
"""
Explanatory illustrations for the paper (reader aids, not new results).

  ill1_bayes_update.png   psychometric function and one Bayesian update for a single test point
  ill2_worked_eye_maps.png   one real eye: Humphrey field, staircase estimate, DAVES estimate, error maps
  ill3_point_trace.png    trial-by-trial trace of one test point: staircase vs DAVES with gaze gate
  ill4_spatial_prior.png  how neighbours shape the prior (C1)
  ill5_early_stopping.png running mean and stopping band for one abnormal and one normal eye (C2 rule)
Also writes worked_example.csv (numbers quoted in Section 5.5).

Usage:
    python -m daves.illustrations --data data/alldata.json --outdir results
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from daves.innovations import CEILING_DB, FL, FLOOR_DB, SD_NEIGHBOUR, W_WIDE
from daves.layout import POS, farthest_point_order, grid_dist
from daves.replay_uwhvf import load_first_visits
from daves.simulate import TESTS, Bayes, Stair, logistic, make_tables

BLUE, GREY, ORANGE, RED = "#2f6fdb", "#9a9a9a", "#d9822b", "#c0392b"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def cfg_tables():
    cfg = dict(TESTS["field"]); cfg["fl"] = FL
    cfg["xmin"] = min(-2.0, -(CEILING_DB + 1.0) / 10.0)
    return cfg, make_tables(cfg)


def trace_point(est, theta, beta, cfg, rng, gate):
    """Like simulate.run_item but records every presentation."""
    log = []
    while not est.done():
        x = est.next()
        lost = rng.random() < cfg["fl"]
        if lost:
            seen = rng.random() < cfg["guess"]
        else:
            seen = rng.random() < cfg["guess"] + (1 - cfg["guess"] - cfg["lapse"]) * logistic(beta * (x - theta))
        used = not (lost and gate)
        if used:
            est.update(seen)
        log.append(dict(db=-10 * x, seen=seen, lost=lost, used=used, est=-10 * est.estimate, sd=10 * est.sd if hasattr(est, "sd") else np.nan))
    return log


def heat(ax, vals, title, vmin, vmax, cmap, label=None):
    sc = ax.scatter(POS[:, 1], -POS[:, 0], c=vals, s=520, marker="s", cmap=cmap, vmin=vmin, vmax=vmax, edgecolor="white")
    for (r, c), v in zip(POS, vals):
        ax.text(c, -r, f"{v:.0f}", ha="center", va="center", fontsize=6.5, color="black")
    ax.set_title(title, fontsize=9); ax.set_aspect("equal"); ax.set_xlim(-0.8, 8.8); ax.set_ylim(-7.8, 0.8); ax.axis("off")
    return sc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/alldata.json")
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    cfg, tables = cfg_tables()
    grid, cands, psi = tables

    # ---- Illustration 1: psychometric function and one Bayes update ----
    theta_true, beta = -1.0, 8.0
    xs = np.linspace(-2, 0, 300)
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
    p = cfg["guess"] + (1 - cfg["guess"] - cfg["lapse"]) * logistic(beta * (xs - theta_true))
    ax[0].plot(-10 * xs, p, color=BLUE, lw=2)
    ax[0].axvline(10, color=GREY, ls="--"); ax[0].axhline(0.5 * (1 + cfg["guess"] - cfg["lapse"]), color=GREY, ls=":", lw=0.8)
    ax[0].annotate("threshold: 10 dB\n(brighter stimuli are seen\nmore than half the time)", (10, 0.5), xytext=(19.5, 0.6), fontsize=8, arrowprops=dict(arrowstyle="->", color="black"))
    ax[0].annotate("floor: guessing\nand blinks", (19.5, cfg["guess"]), xytext=(17.0, 0.2), fontsize=8, arrowprops=dict(arrowstyle="->", color="black"), va="center")
    ax[0].set(xlim=(20, 0), ylim=(-0.05, 1.05), xlabel="Stimulus level (dB; larger = dimmer)", ylabel="Probability the patient says 'seen'",
              title="Psychometric function of one test point")
    prior = np.exp(-0.5 * ((grid - cfg["pop_mu"]) / cfg["prior_sd"]) ** 2); prior /= prior.sum()
    ia = int(np.argmin(np.abs(cands - (-1.4))))       # stimulus at 14 dB
    seen_post = prior * psi[ia]; seen_post /= seen_post.sum()
    miss_post = prior * (1 - psi[ia]); miss_post /= miss_post.sum()
    ax[1].plot(-10 * grid, prior / prior.max(), color=GREY, lw=2, label="before the trial (prior)")
    ax[1].plot(-10 * grid, seen_post / prior.max(), color=BLUE, lw=2, label="after 'seen' at 14 dB")
    ax[1].plot(-10 * grid, miss_post / prior.max(), color=ORANGE, lw=2, label="after 'not seen' at 14 dB")
    ax[1].axvline(14, color="k", ls=":", lw=0.8)
    ax[1].set(xlim=(20, 0), ylim=(0, 2.0), yticks=[], xlabel="Possible threshold (dB)", ylabel="Belief (relative)", title="One response sharpens the belief")
    ax[1].legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "ill1_bayes_update.png"), dpi=200); plt.close(fig)

    # ---- Worked example: choose a real abnormal eye with moderate damage ----
    df = load_first_visits(a.data)
    abn = df[(df.mtd <= -6) & (df.mtd >= -10)].sample(40, random_state=a.seed)
    row = abn.iloc[0]
    truth = np.clip(row.sens, FLOOR_DB, CEILING_DB); theta = -truth / 10.0
    rng = np.random.default_rng([a.seed, 99])
    beta_true = cfg["beta"] * rng.uniform(0.75, 1.25)
    order = farthest_point_order()
    est = {"Staircase": np.zeros(54), "DAVES": np.zeros(54)}; trials = {"Staircase": 0, "DAVES": 0}
    logs = {"Staircase": {}, "DAVES": {}}
    for name in est:
        for pt in order:
            e = Stair(cfg, tables) if name == "Staircase" else Bayes(cfg, tables)
            log = trace_point(e, theta[pt], beta_true, cfg, rng, gate=(name == "DAVES"))
            est[name][pt] = -10 * e.estimate; trials[name] += len(log)
            logs[name][pt] = log
    # trace point: where DAVES removes the most error, preferring a point with a discarded fixation loss
    gain = np.abs(est["Staircase"] - truth) - np.abs(est["DAVES"] - truth)
    cand = [pt for pt in np.argsort(-gain)[:8] if any(r["lost"] for r in logs["DAVES"][pt])] or list(np.argsort(-gain)[:1])
    tp = int(cand[0])
    traces = {name: logs[name][tp] for name in est}
    rm = {k: float(np.sqrt(((v - truth) ** 2).mean())) for k, v in est.items()}
    pd.DataFrame([dict(method=k, trials=trials[k], minutes=trials[k] * 1.8 / 60, point_rmse_db=rm[k], mean_sens_est=est[k].mean(),
                       mean_sens_true=truth.mean(), mtd=row.mtd, trace_point=tp, trace_true_db=truth[tp]) for k in est]
                 ).to_csv(os.path.join(a.outdir, "worked_example.csv"), index=False)
    fig, ax = plt.subplots(1, 4, figsize=(11, 3.1))
    heat(ax[0], truth, "Humphrey field (truth, dB)", 0, 19, "viridis")
    heat(ax[1], est["Staircase"], f"Staircase ({trials['Staircase']} presentations)", 0, 19, "viridis")
    sc = heat(ax[2], est["DAVES"], f"DAVES ({trials['DAVES']} presentations)", 0, 19, "viridis")
    err = np.abs(est["Staircase"] - truth) - np.abs(est["DAVES"] - truth)
    heat(ax[3], err, "Error removed by DAVES (dB)", -6, 6, "PuOr_r")
    ax[3].scatter([POS[tp][1]], [-POS[tp][0]], s=700, marker="s", facecolor="none", edgecolor=RED, lw=1.5)
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "ill2_worked_eye_maps.png"), dpi=200); plt.close(fig)

    # ---- Illustration 3: trace of one point ----
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True)
    for k, name in enumerate(("Staircase", "DAVES")):
        L = pd.DataFrame(traces[name]); t = np.arange(1, len(L) + 1)
        ax[k].plot(t, L.est, color=BLUE if name == "DAVES" else GREY, lw=1.6, label="running estimate")
        ax[k].scatter(t[L.seen & L.used], L.db[L.seen & L.used], marker="o", color="#2a9d5c", s=22, label="shown, seen")
        ax[k].scatter(t[~L.seen & L.used], L.db[~L.seen & L.used], marker="x", color=ORANGE, s=22, label="shown, not seen")
        if (~L.used).any():
            ax[k].scatter(t[~L.used], L.db[~L.used], marker="s", facecolor="none", edgecolor=RED, s=40, label="fixation lost, discarded")
        ax[k].axhline(truth[tp], color="k", ls="--", lw=0.9, label=f"truth {truth[tp]:.0f} dB")
        ax[k].set(title=f"{name}: {len(L)} presentations, final {L.est.iloc[-1]:.1f} dB", xlabel="Presentation number")
    ax[0].set_ylabel("Stimulus level / estimate (dB)"); ax[0].legend(frameon=False, fontsize=7.5, loc="center right"); ax[1].legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "ill3_point_trace.png"), dpi=200); plt.close(fig)

    # ---- Illustration 4: spatial prior ----
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
    tgt = int(np.argmin(np.abs(POS - POS.mean(0)).sum(1)))
    near = [j for j in range(54) if j != tgt and grid_dist(tgt, j) <= 1]
    col = np.full(54, 0.0); col[near] = 1; col[tgt] = 2
    ax[0].scatter(POS[:, 1], -POS[:, 0], s=330, marker="s", c=["#dddddd" if c == 0 else BLUE if c == 1 else RED for c in col], edgecolor="white")
    ax[0].set_aspect("equal"); ax[0].axis("off"); ax[0].set_title("Red point's prior is built from its tested\nneighbours (blue), within 6 degrees", fontsize=9)
    mu = -0.6; wide = np.exp(-0.5 * ((grid - cfg["pop_mu"]) / cfg["prior_sd"]) ** 2); wide /= wide.sum()
    narrow = np.exp(-0.5 * ((grid - mu) / SD_NEIGHBOUR) ** 2); narrow /= narrow.sum()
    mix = (1 - W_WIDE) * narrow + W_WIDE * wide
    ax[1].plot(-10 * grid, wide / wide.max(), color=GREY, lw=2, label="population prior (no neighbours)")
    ax[1].plot(-10 * grid, mix / wide.max() * (wide.max() / mix.max()) * 1.0 if False else mix / mix.max(), color=BLUE, lw=2, label="neighbour-centred mixture (C1)")
    ax[1].axvline(6, color="k", ls=":", lw=0.8); ax[1].text(4.8, 1.08, "neighbours\naverage 6 dB", ha="center", fontsize=8)
    ax[1].set(xlim=(20, 0), ylim=(0, 1.5), yticks=[], xlabel="Possible threshold (dB)", ylabel="Belief (each curve scaled to its peak)", title="A narrower prior needs fewer trials")
    ax[1].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "ill4_spatial_prior.png"), dpi=200); plt.close(fig)
    # ---- Illustration 5: early stopping on two eyes (uses the shipped per-point log) ----
    pts_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reference_results", "innov_points.csv")
    if os.path.exists(pts_path):
        pts = pd.read_csv(pts_path); pts = pts[pts.variant == "spatial"].sort_values(["eye", "k"])
        eyes = sorted(pts.eye.unique()); lab = pts.groupby("eye").label.first()
        E = np.stack([pts[pts.eye == e].est_db.to_numpy() for e in eyes]); y = np.array([lab[e] for e in eyes])
        tau = np.percentile(E[y == 0].mean(1), 10)
        z, kmin, kmin_n = 3.0, 6, 27
        def run(i):
            cs, cq = np.cumsum(E[i]), np.cumsum(E[i] ** 2); rows = []
            for k in range(2, 55):
                ms = cs[k - 1] / k; var = max(cq[k - 1] / k - ms ** 2, 0) * k / (k - 1)
                rows.append((k, ms, np.sqrt(var / k * (1 - k / 54))))
            stop = None
            for k, ms, se in rows:
                if k >= kmin and abs(ms - tau) > z * se and (ms < tau or k >= kmin_n):
                    stop = k; break
            return np.array(rows), stop
        ab = [i for i in range(len(y)) if y[i] == 1 and run(i)[1] and 8 <= run(i)[1] <= 14]
        no = [i for i in range(len(y)) if y[i] == 0 and run(i)[1] and run(i)[1] >= 27]
        if ab and no:
            fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
            for a_, i, name in zip(ax, (ab[0], no[0]), ("Abnormal eye", "Normal eye")):
                R, stop = run(i)
                a_.fill_between(R[:, 0], R[:, 1] - z * R[:, 2], R[:, 1] + z * R[:, 2], color=BLUE, alpha=0.18, label="running mean \u00b1 3 standard errors")
                a_.plot(R[:, 0], R[:, 1], color=BLUE, lw=1.8)
                a_.axhline(tau, color="k", ls="--", lw=0.9, label=f"decision level {tau:.1f} dB")
                a_.axvline(stop, color=RED, ls=":"); a_.text(stop + 0.7, tau + 2.2, f"stop at point {stop}\nof 54", color=RED, fontsize=8)
                a_.set(title=name, xlabel="Points tested so far", xlim=(2, 54))
            ax[0].set_ylabel("Running mean sensitivity (dB)"); ax[0].legend(frameon=False, fontsize=7.5, loc="upper right")
            fig.tight_layout(); fig.savefig(os.path.join(a.outdir, "ill5_early_stopping.png"), dpi=200); plt.close(fig)
    print("Saved illustrations to", a.outdir)


if __name__ == "__main__":
    main()
