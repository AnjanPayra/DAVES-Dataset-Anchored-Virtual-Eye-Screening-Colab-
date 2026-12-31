#!/usr/bin/env python3
"""
Monte-Carlo simulation of GA-BAT (Bayesian, gaze-gated) versus a fixed-step staircase.

Virtual observers have a true threshold per test, a psychometric function, fixation losses
and day-to-day variability. The output CSV uses the same schema that analyze.py expects for
real data, so you can test the whole analysis pipeline before collecting any participants.

THIS IS SIMULATED DATA. Do not report it as experimental results.

Assumptions (edit TESTS to change them):
  * A fixation-lost trial puts the stimulus on the wrong retinal location, so the observer
    answers at the guess rate. GA-BAT discards and re-queues such trials (they still cost time).
    The staircase has no gaze gate, so it treats them as real responses.
  * The estimators assume a psychometric slope that differs from each observer's true slope.
  * Both methods see the same day-to-day shift for the same subject and session.

Usage:
    python -m daves.simulate --subjects 40 --seed 1 --out sim_results.csv
"""
import argparse

import numpy as np
import pandas as pd

# x = stimulus strength, higher = easier. clinical value = scale * x.
TESTS = {
    "acuity": dict(
        unit="logMAR", scale=-1.0, xmin=-1.2, xmax=0.3, pop_mu=-0.05, pop_sd=0.15, prior_sd=0.35,
        beta=25.0, guess=0.25, lapse=0.02, day_sd=0.03, ref_sd=0.02, fl=0.03, sec=2.4,
        n_items=1, item_sd=0.0, sd_stop=0.04, n_min=8, n_max=40, rev=8, use=6, step=0.1),
    "contrast": dict(
        unit="logCS", scale=-1.0, xmin=-2.4, xmax=0.0, pop_mu=-1.7, pop_sd=0.2, prior_sd=0.4,
        beta=8.0, guess=0.25, lapse=0.02, day_sd=0.04, ref_sd=0.03, fl=0.03, sec=2.4,
        n_items=1, item_sd=0.0, sd_stop=0.06, n_min=8, n_max=40, rev=8, use=6, step=0.1),
    "field": dict(
        unit="dB", scale=-10.0, xmin=-2.0, xmax=0.0, pop_mu=-1.3, pop_sd=0.3, prior_sd=0.4,
        beta=8.0, guess=0.03, lapse=0.03, day_sd=0.03, ref_sd=0.03, fl=0.08, sec=1.8,
        n_items=52, item_sd=0.15, sd_stop=0.12, n_min=4, n_max=12, rev=4, use=3, step=0.1),
}
METHODS = ("Fixed staircase", "GA-BAT")
STAIR_MAX_TRIALS = 60


def logistic(z):
    return 1.0 / (1.0 + np.exp(-z))


def entropy_rows(p):
    return -(p * np.log(p + 1e-12)).sum(axis=1)


class Bayes:
    """Grid posterior over theta with expected-entropy stimulus selection."""

    def __init__(self, cfg, tables):
        self.cfg = cfg
        self.grid, self.cands, self.psi = tables
        prior = np.exp(-0.5 * ((self.grid - cfg["pop_mu"]) / cfg["prior_sd"]) ** 2)
        self.post = prior / prior.sum()
        self.n = 0
        self.idx = 0
        self._stats()

    def _stats(self):
        self.mean = float((self.grid * self.post).sum())
        self.sd = float(np.sqrt((self.post * (self.grid - self.mean) ** 2).sum()))

    def done(self):
        c = self.cfg
        return (self.sd <= c["sd_stop"] and self.n >= c["n_min"]) or self.n >= c["n_max"]

    def next(self):
        p1 = np.clip(self.psi @ self.post, 1e-9, 1 - 1e-9)
        seen_post = self.psi * self.post
        miss_post = (1.0 - self.psi) * self.post
        h1 = entropy_rows(seen_post / p1[:, None])
        h0 = entropy_rows(miss_post / (1.0 - p1)[:, None])
        self.idx = int(np.argmin(p1 * h1 + (1.0 - p1) * h0))
        return float(self.cands[self.idx])

    def update(self, seen):
        lik = self.psi[self.idx] if seen else 1.0 - self.psi[self.idx]
        self.post = self.post * lik
        self.post /= self.post.sum()
        self.n += 1
        self._stats()

    @property
    def estimate(self):
        return self.mean


class Stair:
    """Fixed-step 1-up/1-down staircase; threshold = mean of the last reversals."""

    def __init__(self, cfg, tables):
        self.cfg = cfg
        self.x = float(np.clip(cfg["pop_mu"] + 0.4, cfg["xmin"], cfg["xmax"]))
        self.n = 0
        self.last_dir = 0
        self.rev = []

    def done(self):
        return len(self.rev) >= self.cfg["rev"] or self.n >= STAIR_MAX_TRIALS

    def next(self):
        self.shown = self.x
        return self.shown

    def update(self, seen):
        c = self.cfg
        self.n += 1
        d = -1 if seen else 1
        if self.last_dir != 0 and d != self.last_dir:
            self.rev.append(self.shown)
        self.last_dir = d
        self.x = float(np.clip(self.x + d * c["step"], c["xmin"], c["xmax"]))

    @property
    def estimate(self):
        if not self.rev:
            return self.x
        return float(np.mean(self.rev[-self.cfg["use"]:]))


def make_tables(cfg):
    grid = np.linspace(cfg["xmin"], cfg["xmax"], 200)
    cands = np.arange(cfg["xmin"], cfg["xmax"] + 1e-9, 0.05)
    psi = cfg["guess"] + (1 - cfg["guess"] - cfg["lapse"]) * logistic(cfg["beta"] * (cands[:, None] - grid[None, :]))
    return grid, cands, psi


def run_item(est, theta, beta_true, cfg, rng, gaze_gate):
    """Run one threshold to completion. Returns the number of trials PRESENTED."""
    presented = 0
    while not est.done():
        x = est.next()
        presented += 1
        if rng.random() < cfg["fl"]:
            if gaze_gate:
                continue                       # discarded and re-queued
            seen = rng.random() < cfg["guess"]  # stimulus landed elsewhere: chance response
        else:
            p = cfg["guess"] + (1 - cfg["guess"] - cfg["lapse"]) * logistic(beta_true * (x - theta))
            seen = rng.random() < p
        est.update(seen)
    return presented


def simulate(n_subjects, seed):
    rng = np.random.default_rng(seed)
    tables = {t: make_tables(c) for t, c in TESTS.items()}
    rows = []

    for sid in range(n_subjects):
        for test, cfg in TESTS.items():
            lo, hi = cfg["xmin"] + 0.2, cfg["xmax"] - 0.2
            theta = float(np.clip(rng.normal(cfg["pop_mu"], cfg["pop_sd"]), lo, hi))
            offsets = rng.normal(0, cfg["item_sd"], cfg["n_items"]) if cfg["n_items"] > 1 else np.zeros(1)
            beta_true = cfg["beta"] * rng.uniform(0.75, 1.25)
            reference_x = theta + offsets.mean() + rng.normal(0, cfg["ref_sd"])

            for session in (1, 2):
                day = rng.normal(0, cfg["day_sd"])
                for method in METHODS:
                    est_values, presented = [], 0
                    for off in offsets:
                        est = Bayes(cfg, tables[test]) if method == "GA-BAT" else Stair(cfg, tables[test])
                        presented += run_item(est, theta + day + off, beta_true, cfg, rng, gaze_gate=(method == "GA-BAT"))
                        est_values.append(est.estimate)
                    duration = float(rng.normal(cfg["sec"], 0.3, presented).clip(0.8).sum())
                    rows.append(dict(
                        subject=sid, session=session, test=test, method=method, unit=cfg["unit"],
                        reference=cfg["scale"] * reference_x,
                        estimate=cfg["scale"] * float(np.mean(est_values)),
                        n_trials=presented, duration_s=duration))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subjects", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="sim_results.csv")
    args = ap.parse_args()

    df = simulate(args.subjects, args.seed)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out} (SIMULATED data)")
