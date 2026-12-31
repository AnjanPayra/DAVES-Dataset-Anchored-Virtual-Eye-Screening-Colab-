#!/usr/bin/env python3
"""
Write a SYNTHETIC demo dataset in the UWHVF file format, so every script runs offline and in CI.

The fields are generated, not measured: healthy eyes are a flat 30 dB with noise, damaged eyes carry a
smooth arcuate-like defect. They are good for smoke tests and demos only. Never report results from them.

Usage:
    python -m daves.demo_data --out data/demo/alldata_demo.json --patients 120
"""
import argparse
import json
import os

import numpy as np

from daves.layout import POS


def make_field(rng, damaged):
    sens = 30.0 + rng.normal(0, 1.2, 54)
    if damaged:
        centre = POS[rng.integers(0, 54)]
        depth, width = rng.uniform(8, 22), rng.uniform(1.2, 2.5)
        d = np.linalg.norm(POS - centre, axis=1)
        sens = sens - depth * np.exp(-0.5 * (d / width) ** 2) - rng.uniform(0, 3)
    return np.clip(sens, 0, 40)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/demo/alldata_demo.json")
    ap.add_argument("--patients", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    data = {}
    for i in range(a.patients):
        damaged = i % 2 == 0
        sens = make_field(rng, damaged)
        td = sens - 30.0
        data[str(i)] = {"R": [{"age": int(rng.integers(40, 85)), "hvf_seq": sens.round(1).tolist(), "td_seq": td.round(1).tolist()}], "L": []}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"note": "SYNTHETIC demo data in UWHVF format. Not real patients.", "data": data}, f)
    print("Wrote", a.out)


if __name__ == "__main__":
    main()
