#!/usr/bin/env python3
"""
Head-to-head benchmark: DAVES against five established perimetric strategies, on the same virtual observers.

Every strategy tests the same real UWHVF fields (headset-free replay), under the same observer model
(psychometric slope jitter, 8% fixation losses, 19 dB display ceiling). Each eye is tested twice per strategy
(independent response noise, same eye and same slope) so that test-retest repeatability can be measured.

Comparators (re-implemented here from their published descriptions; they are NOT the vendors' code):
  M1  Staircase 1-1        fixed 1 dB up/down staircase, mean of last reversals (the baseline of the main paper)
  M2  Full threshold 4-2   4 dB then 2 dB bracketing, estimate = last seen level (Humphrey full-threshold style)
  M3  ZEST                 Bayesian, stimulus at the posterior mean (Turpin et al. 2003), no spatial prior, no gaze gate
  M4  Primed ZEST          ZEST whose prior is centred on already-tested neighbours (growth-pattern priming in the
                           spirit of SITA-type strategies; a simplified stand-in, not the proprietary SITA)
  M5  Suprathreshold       one fixed stimulus (13 dB) per point, a second presentation if missed (screening strategy)
Proposed:
  P1  DAVES                Bayesian expected-entropy stimulus choice + gaze gate (headline method)
  P2  DAVES + C1           DAVES with the spatially coupled prior (Section 7.7)

Usage:
    python -m daves.benchmark --data data/alldata.json --per-class 100 --out results/benchmark_eyes.csv
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from daves.innovations import CEILING_DB, FL, FLOOR_DB, SD_NEIGHBOUR, W_WIDE, BayesPrior
from daves.layout import farthest_point_order, grid_dist
from daves.replay_uwhvf import load_first_visits
from daves.simulate import TESTS, Bayes, Stair, logistic, make_tables, run_item

METHODS = ["Staircase 1-1", "Full threshold 4-2", "ZEST", "Primed ZEST", "Suprathreshold", "DAVES", "DAVES + C1"]
SUPRA_DB = 13.0


class Bracket42:
    """4 dB then 2 dB bracketing; stops at the second reversal; estimate = last seen level."""

    def __init__(self, cfg, tables, x0=-1.5):
        self.cfg, self.x, self.n, self.rev, self.last_dir, self.step = cfg, x0, 0, 0, 0, 0.4
        self.last_seen = None

    def done(self):
        return self.rev >= 2 or self.n >= 30

    def next(self):
        self.shown = self.x
        return self.shown

    def update(self, seen):
        c = self.cfg
        self.n += 1
        d = -1 if seen else 1
        if seen:
            self.last_seen = self.shown
        if self.last_dir != 0 and d != self.last_dir:
            self.rev += 1
            self.step = 0.2
        self.last_dir = d
        self.x = float(np.clip(self.x + d * self.step, c["xmin"], c["xmax"]))

    @property
    def estimate(self):
        return self.last_seen if self.last_seen is not None else self.x


class ZEST(Bayes):
    """Stimulus at the posterior mean (ZEST); same posterior update and stopping rule as DAVES."""

    def next(self):
        self.idx = int(np.argmin(np.abs(self.cands - self.mean)))
        return float(self.cands[self.idx])


class ZESTPrior(BayesPrior):
    def next(self):
        self.idx = int(np.argmin(np.abs(self.cands - self.mean)))
        return float(self.cands[self.idx])


def _response(x, theta, beta, cfg, rng):
    if rng.random() < cfg["fl"]:
        return rng.random() < cfg["guess"]
    p = cfg["guess"] + (1 - cfg["guess"] - cfg["lapse"]) * logistic(beta * (x - theta))
    return rng.random() < p


def run_eye(args):
    return _run(args)[0]


def _run(args):
    """Returns (summary dict, per-point estimates in dB, per-point truth in dB)."""
    eye_id, sens, label, mname, rep, seed = args
    cfg = dict(TESTS["field"]); cfg["fl"] = FL
    cfg["xmin"] = min(-2.0, -(CEILING_DB + 1.0) / 10.0)
    tables = make_tables(cfg)
    rng = np.random.default_rng([seed, eye_id, METHODS.index(mname), rep])
    beta_rng = np.random.default_rng([seed, eye_id])           # slope belongs to the eye, not to the repeat
    beta = cfg["beta"] * beta_rng.uniform(0.75, 1.25)
    truth = np.clip(sens, FLOOR_DB, CEILING_DB)
    theta = -truth / 10.0
    order = farthest_point_order()
    est = np.full(54, np.nan)
    presented, missed = 0, np.nan

    if mname == "Suprathreshold":
        x, miss = -SUPRA_DB / 10.0, 0
        for pt in order:
            seen = False
            for _ in range(2):
                presented += 1
                if _response(x, theta[pt], beta, cfg, rng):
                    seen = True
                    break
            miss += (not seen)
        missed = miss
    else:
        spatial = mname in ("Primed ZEST", "DAVES + C1")
        done = {}
        for pt in order:
            mu = None
            if spatial and done:
                for radius in (1, 2):
                    near = [done[j] for j in done if grid_dist(pt, j) <= radius]
                    if near:
                        mu = float(np.mean(near)); break
            if mname == "Staircase 1-1":
                e = Stair(cfg, tables)
            elif mname == "Full threshold 4-2":
                e = Bracket42(cfg, tables)
            elif mname == "ZEST":
                e = ZEST(cfg, tables)
            elif mname == "Primed ZEST":
                e = ZESTPrior(cfg, tables, mu, SD_NEIGHBOUR, W_WIDE) if mu is not None else ZEST(cfg, tables)
            elif mname == "DAVES":
                e = Bayes(cfg, tables)
            else:
                e = BayesPrior(cfg, tables, mu, SD_NEIGHBOUR, W_WIDE) if mu is not None else Bayes(cfg, tables)
            gate = mname in ("DAVES", "DAVES + C1")
            if mname in ("Staircase 1-1", "ZEST", "Primed ZEST", "DAVES", "DAVES + C1"):
                presented += run_item(e, theta[pt], beta, cfg, rng, gaze_gate=gate)
            else:                                              # bracketing: same observer, no gate
                while not e.done():
                    x = e.next(); presented += 1
                    e.update(_response(x, theta[pt], beta, cfg, rng))
            est[pt] = -10.0 * e.estimate
            done[pt] = e.estimate
    secs = float(rng.normal(cfg["sec"], 0.3, presented).clip(0.8).sum())
    ok = ~np.isnan(est)
    return dict(eye=eye_id, label=label, method=mname, rep=rep, true_ms=truth.mean(),
                est_ms=est.mean() if ok.all() else np.nan,
                point_rmse=float(np.sqrt(((est - truth) ** 2).mean())) if ok.all() else np.nan,
                point_mae=float(np.abs(est - truth).mean()) if ok.all() else np.nan,
                n_trials=presented, duration_s=secs, missed_points=missed), est, truth


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/alldata.json")
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--out", default="results/benchmark_eyes.csv")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df = load_first_visits(a.data)
    abn, nor = df[df.mtd <= -3.0], df[df.mtd > -2.0]
    sample = pd.concat([abn.sample(a.per_class, random_state=a.seed).assign(label=1),
                        nor.sample(a.per_class, random_state=a.seed).assign(label=0)]).reset_index(drop=True)
    jobs = [(i, r.sens, int(r.label), m, rep, a.seed) for i, r in sample.iterrows() for m in METHODS for rep in (0, 1)]
    out = []
    with Pool(a.procs) as p:
        for n, row in enumerate(p.imap_unordered(run_eye, jobs, chunksize=4), 1):
            out.append(row)
            if n % 200 == 0:
                print(f"  {n}/{len(jobs)} runs", flush=True)
    pd.DataFrame(out).sort_values(["method", "eye", "rep"]).to_csv(a.out, index=False)
    print("Saved", a.out)


if __name__ == "__main__":
    main()
