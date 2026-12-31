#!/usr/bin/env python3
"""Table 14: robustness of the spatial prior to its two settings (one at a time). Writes <outdir>/c1_sensitivity.csv.

Usage:
    python -m daves.c1_sensitivity --data data/alldata.json --outdir results
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from daves.innovations import SD_NEIGHBOUR, W_WIDE, run_eye
from daves.replay_uwhvf import load_first_visits

SETTINGS = [("wide prior only (base)", "base", SD_NEIGHBOUR, W_WIDE), ("default", "spatial", 0.30, 0.20),
            ("sd=2 dB, w=0.2", "spatial", 0.20, 0.20), ("sd=4.5 dB, w=0.2", "spatial", 0.45, 0.20),
            ("sd=3 dB, w=0.05", "spatial", 0.30, 0.05), ("sd=3 dB, w=0.4", "spatial", 0.30, 0.40)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/alldata.json")
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--outdir", default="results")
    a = ap.parse_args()
    df = load_first_visits(a.data)
    abn, nor = df[df.mtd <= -3.0], df[df.mtd > -2.0]
    sample = pd.concat([abn.sample(a.per_class, random_state=a.seed).assign(label=1),
                        nor.sample(a.per_class, random_state=a.seed).assign(label=0)]).reset_index(drop=True)
    rows = []
    with Pool(2) as p:
        for name, variant, sd, w in SETTINGS:
            jobs = [(i, r.sens, int(r.label), variant, a.seed, sd, w) for i, r in sample.iterrows()]
            res = [x for chunk in p.imap_unordered(run_eye, jobs, chunksize=4) for x in chunk]
            d = pd.DataFrame(res, columns=["eye", "label", "variant", "k", "pt", "truth", "est", "sd", "acc", "pres"])
            d["e"] = d.est - d.truth
            g = d.groupby("eye").agg(rmse=("e", lambda x: float(np.sqrt((x ** 2).mean()))), trials=("pres", "sum"), bias=("e", "mean"))
            rows.append(dict(setting=name, sd_neighbour_db=None if variant == "base" else sd * 10,
                             w_wide=None if variant == "base" else w, point_rmse_db=g.rmse.mean(),
                             trials_per_eye=g.trials.mean(), bias_db=g.bias.mean()))
    t = pd.DataFrame(rows)
    os.makedirs(a.outdir, exist_ok=True)
    t.to_csv(os.path.join(a.outdir, "c1_sensitivity.csv"), index=False)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
