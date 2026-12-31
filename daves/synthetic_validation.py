#!/usr/bin/env python3
"""
Synthetic validation of gaze_health_metrics.py (no real recordings needed).

Checks, with known ground truth:
  1. saccade detection: detected / true saccade count
  2. cohort flagging: how often typical recordings are flagged (false flags) and how often
     injected atypical recordings (slow saccades, noisy fixation) are flagged
  3. physiology: heart-rate error and recovery of known EDA responses

This validates the CODE, not clinical performance. Real recordings behave differently.

Usage:
    python -m daves.synthetic_validation --repeats 20 --out results/synthetic_validation.csv
"""
import argparse

import numpy as np
import pandas as pd

from daves.gaze_health_metrics import cohort_flags, eye_metrics, physio_metrics, synth_recording


def gaze_trial(rng, z_flag, n_typical=40, n_atypical=3):
    rows, truth, kinds = [], [], []
    for _ in range(n_typical):
        x, y, n = synth_recording(rng, slow=1 + rng.normal(0, 0.05), return_truth=True)
        m = eye_metrics(x, y, 250)
        rows.append(dict(id=len(rows), **m)); truth.append(n); kinds.append("typical")
    for kind, slow, noisy in (("slow saccades", 1.7, 1.0), ("noisy fixation", 1.0, 4.0)):
        for _ in range(n_atypical):
            x, y, n = synth_recording(rng, slow=slow, noisy=noisy, return_truth=True)
            m = eye_metrics(x, y, 250)
            rows.append(dict(id=len(rows), **m)); truth.append(n); kinds.append(kind)
    df = cohort_flags(pd.DataFrame(rows), "id", z_flag=z_flag)
    df["kind"] = kinds
    df["true_saccades"] = truth
    df["detected_ratio"] = df.saccades_per_s * df.duration_s / df.true_saccades
    df["flagged"] = df.unusual_vs_cohort != ""
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--out", default="results/synthetic_validation.csv")
    a = ap.parse_args()

    out = []
    for z in (2.5, 3.5):
        parts = [gaze_trial(np.random.default_rng(1000 + i), z) for i in range(a.repeats)]
        d = pd.concat(parts)
        out.append(dict(check=f"saccade detection ratio (detected/true), typical", value=d[d.kind == "typical"].detected_ratio.mean(), z_flag=z))
        for kind in ("typical", "slow saccades", "noisy fixation"):
            out.append(dict(check=f"flag rate: {kind}", value=d[d.kind == kind].flagged.mean(), z_flag=z))

    rng = np.random.default_rng(7)
    hr_err, scr_found = [], []
    for _ in range(a.repeats):
        t = np.arange(0, 300, 0.25)
        eda = 2 + 0.3 * np.sin(t / 50) + np.where((t % 30) < 3, 0.4 * np.exp(-(t % 30) / 1.5), 0) + rng.normal(0, 0.005, len(t))
        true_hr = rng.uniform(60, 90)
        hr = true_hr + rng.normal(0, 2, len(t))
        m = physio_metrics(t, hr, eda)
        hr_err.append(abs(m["hr_mean_bpm"] - true_hr))
        scr_found.append(m["scr_per_min"] / 2.0)   # truth: one response per 30 s = 2 per minute
    out.append(dict(check="heart rate absolute error (bpm)", value=float(np.mean(hr_err)), z_flag=np.nan))
    out.append(dict(check="EDA responses recovered (found/true)", value=float(np.mean(scr_found)), z_flag=np.nan))

    res = pd.DataFrame(out)
    res.to_csv(a.out, index=False)
    pd.set_option("display.width", 160)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
