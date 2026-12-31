#!/usr/bin/env python3
"""
Ablation, display-range and fixation-loss experiments on virtual observers built from real
UWHVF Humphrey fields (see replay_uwhvf.py for the assumptions).

Configurations
  stair_19        fixed staircase, no gaze gate, ceiling 19 dB, fixation loss 8%
  gabat_nogate_19 Bayesian estimator without the gaze gate
  gabat_19        full GA-BAT
  gabat_15/25/30  full GA-BAT with other display ceilings
  stair_fl0/16    staircase with 0% / 16% fixation loss
  gabat_fl0/16    GA-BAT with 0% / 16% fixation loss

Usage:
    python -m daves.replay_experiments --data data/alldata.json --per-class 60 --out results/experiments.csv
"""
import argparse
import os

import numpy as np
import pandas as pd

from daves.replay_uwhvf import load_first_visits, roc, sens_at_spec
from daves.simulate import TESTS, Bayes, Stair, make_tables, run_item

CONFIGS = [
    # name, method, gaze_gate, ceiling_db, fixation_loss
    ("stair_19", "Fixed staircase", False, 19, 0.08),
    ("gabat_nogate_19", "GA-BAT", False, 19, 0.08),
    ("gabat_19", "GA-BAT", True, 19, 0.08),
    ("gabat_15", "GA-BAT", True, 15, 0.08),
    ("gabat_25", "GA-BAT", True, 25, 0.08),
    ("gabat_30", "GA-BAT", True, 30, 0.08),
    ("stair_fl0", "Fixed staircase", False, 19, 0.0),
    ("gabat_fl0", "GA-BAT", True, 19, 0.0),
    ("stair_fl16", "Fixed staircase", False, 19, 0.16),
    ("gabat_fl16", "GA-BAT", True, 19, 0.16),
]


def run_config(sample, method, gate, ceiling_db, fl, seed):
    cfg = dict(TESTS["field"])
    cfg["xmin"] = min(-2.0, -(ceiling_db + 1.0) / 10.0)
    cfg["fl"] = fl
    tables = make_tables(cfg)
    rng = np.random.default_rng(seed)
    rows = []
    for _, row in sample.iterrows():
        truth = np.clip(row.sens, 1.0, ceiling_db)
        theta = -truth / 10.0
        beta_true = cfg["beta"] * rng.uniform(0.75, 1.25)
        est_db, presented = [], 0
        for th in theta:
            est = Bayes(cfg, tables) if method == "GA-BAT" else Stair(cfg, tables)
            presented += run_item(est, th, beta_true, cfg, rng, gaze_gate=gate)
            est_db.append(-10.0 * est.estimate)
        est_db = np.asarray(est_db)
        rows.append(dict(label=row.label, true_ms=truth.mean(), est_ms=est_db.mean(),
                         rmse=float(np.sqrt(((est_db - truth) ** 2).mean())), trials=presented,
                         duration=float(rng.normal(cfg["sec"], 0.3, presented).clip(0.8).sum())))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/alldata.json")
    ap.add_argument("--per-class", type=int, default=60)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="results/experiments.csv")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    df = load_first_visits(a.data)
    abn, nor = df[df.mtd <= -3.0], df[df.mtd > -2.0]
    sample = pd.concat([abn.sample(a.per_class, random_state=a.seed).assign(label=1),
                        nor.sample(a.per_class, random_state=a.seed).assign(label=0)]).reset_index(drop=True)

    out = []
    for name, method, gate, ceiling, fl in CONFIGS:
        r = run_config(sample, method, gate, ceiling, fl, a.seed)
        d = r.est_ms - r.true_ms
        _, _, auc = roc(r.label, -r.est_ms)
        _, _, auc_ub = roc(r.label, -r.true_ms)
        out.append(dict(config=name, method=method, gaze_gate=gate, ceiling_db=ceiling, fixation_loss=fl,
                        eyes=len(r), bias_db=d.mean(), loa_halfwidth_db=1.96 * d.std(ddof=1),
                        point_rmse_db=r.rmse.mean(), mean_trials=r.trials.mean(), mean_duration_s=r.duration.mean(),
                        auc=auc, auc_upper_bound=auc_ub, sens_at_90_spec=sens_at_spec(r.label, -r.est_ms)))
        print(f"{name:16s} rmse {r.rmse.mean():.2f} dB  trials {r.trials.mean():.0f}  auc {auc:.3f} (ub {auc_ub:.3f})", flush=True)
        pd.DataFrame(out).to_csv(a.out, index=False)
    print(f"Saved {a.out}")


if __name__ == "__main__":
    main()
