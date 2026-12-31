#!/usr/bin/env python3
"""
Extended contributions of DAVES, tested on real UWHVF fields (headset-free replay).

  C1  Spatially coupled prior: each point's prior is a mixture of a narrow Gaussian centred on its already-tested
      neighbours' estimates and the wide population prior (robust to scotoma edges).
  C2  Sequential early stopping over a maximin-ordered point list (analysis: innovation_stats.py).
  C3  Reliability-aware deferral using posterior uncertainty and discarded-trial rate (analysis: innovation_stats.py).

This script runs the replay with per-point logging for two variants on the same eyes:
  base     = DAVES with the wide population prior (as in the headline run), maximin point order
  spatial  = DAVES with the spatially coupled prior (C1)

Usage:
    python -m daves.innovations --data data/alldata.json --per-class 100 --out results/innov_points.csv
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from daves.layout import POS, farthest_point_order, grid_dist
from daves.replay_uwhvf import load_first_visits
from daves.simulate import TESTS, Bayes, make_tables, run_item

SD_NEIGHBOUR = 0.30   # strength units (3 dB): spread of a point around its neighbours' mean
W_WIDE = 0.20         # weight kept on the wide population prior (robustness)
CEILING_DB, FLOOR_DB, FL = 19.0, 1.0, 0.08


class BayesPrior(Bayes):
    """Bayes estimator whose prior is a mixture: (1-w) N(mu, sd) + w N(pop_mu, prior_sd)."""

    def __init__(self, cfg, tables, mu, sd=SD_NEIGHBOUR, w_wide=W_WIDE):
        super().__init__(cfg, tables)
        g = self.grid
        narrow = np.exp(-0.5 * ((g - mu) / sd) ** 2)
        wide = np.exp(-0.5 * ((g - cfg["pop_mu"]) / cfg["prior_sd"]) ** 2)
        prior = (1 - w_wide) * narrow / narrow.sum() + w_wide * wide / wide.sum()
        self.post = prior / prior.sum()
        self._stats()


def run_eye(args):
    eye_id, sens, label, variant, seed, sd_n, w_wide = args
    cfg = dict(TESTS["field"]); cfg["fl"] = FL
    cfg["xmin"] = min(-2.0, -(CEILING_DB + 1.0) / 10.0)
    tables = make_tables(cfg)
    rng = np.random.default_rng([seed, eye_id])
    beta_true = cfg["beta"] * rng.uniform(0.75, 1.25)
    truth = np.clip(sens, FLOOR_DB, CEILING_DB)
    order = farthest_point_order()
    est_theta = {}
    rows = []
    for k, pt in enumerate(order):
        mu = None
        if variant == "spatial" and est_theta:
            for radius in (1, 2):
                near = [est_theta[j] for j in est_theta if grid_dist(pt, j) <= radius]
                if near:
                    mu = float(np.mean(near)); break
        est = BayesPrior(cfg, tables, mu, sd_n, w_wide) if mu is not None else Bayes(cfg, tables)
        presented = run_item(est, -truth[pt] / 10.0, beta_true, cfg, rng, gaze_gate=True)
        est_theta[pt] = est.estimate
        rows.append((eye_id, label, variant, k, pt, truth[pt], -10 * est.estimate, 10 * est.sd, est.n, presented))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/alldata.json")
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--sd-neighbour", type=float, default=SD_NEIGHBOUR)
    ap.add_argument("--w-wide", type=float, default=W_WIDE)
    ap.add_argument("--variants", default="base,spatial")
    ap.add_argument("--exclude-seed", type=int, default=None,
                    help="exclude every eye drawn with this seed (for a held-out sample)")
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--out", default="results/innov_points.csv")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    df = load_first_visits(a.data)
    abn, nor = df[df.mtd <= -3.0], df[df.mtd > -2.0]
    if a.exclude_seed is not None:
        used = pd.concat([abn.sample(a.per_class, random_state=a.exclude_seed), nor.sample(a.per_class, random_state=a.exclude_seed)])
        key = set(zip(used.patient, used.eye))
        abn = abn[[(p, e) not in key for p, e in zip(abn.patient, abn.eye)]]
        nor = nor[[(p, e) not in key for p, e in zip(nor.patient, nor.eye)]]
    sample = pd.concat([abn.sample(a.per_class, random_state=a.seed).assign(label=1),
                        nor.sample(a.per_class, random_state=a.seed).assign(label=0)]).reset_index(drop=True)
    jobs = [(i, r.sens, int(r.label), v, a.seed, a.sd_neighbour, a.w_wide)
            for i, r in sample.iterrows() for v in a.variants.split(",")]
    out = []
    with Pool(a.procs) as p:
        for n, rows in enumerate(p.imap_unordered(run_eye, jobs, chunksize=1), 1):
            out.extend(rows)
            if n % 20 == 0:
                print(f"  {n}/{len(jobs)} eye-runs", flush=True)
    cols = ["eye", "label", "variant", "k", "pt", "truth_db", "est_db", "sd_db", "accepted", "presented"]
    pd.DataFrame(out, columns=cols).sort_values(["variant", "eye", "k"]).to_csv(a.out, index=False)
    print("Saved", a.out)


if __name__ == "__main__":
    main()
