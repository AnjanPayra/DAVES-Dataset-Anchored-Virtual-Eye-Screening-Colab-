#!/usr/bin/env python3
"""
Headset-free eye-movement and basic physiological metrics from open VR lab recordings.

Works on any recording that has gaze x/y in degrees at a known sampling rate, for example
GazeBaseVR (407 participants, 250 Hz, Lohr et al. 2023), and optionally a physiology file with
heart rate and electrodermal activity (EDA), for example cybersickness datasets recorded with
an Empatica E4.

Metrics per recording
  Eye movements : saccade rate, mean amplitude, mean peak velocity, main-sequence slope,
                  fixation stability (BCEA), data loss, blink-like dropout rate
  Physiology    : mean heart rate, heart-rate SD, tonic EDA, EDA response (SCR) rate

Results are compared with the cohort the recordings came from (z-scores). A flag means
"unusual compared with this cohort, worth a closer look". It is NOT a diagnosis, and healthy
young cohorts are not a reference for patients or older adults.

Usage:
    python gaze_health_metrics.py --demo
    python gaze_health_metrics.py --gaze-dir path/to/csvs --x-col x --y-col y --hz 250
    python gaze_health_metrics.py --physio file.csv --time-col t --hr-col hr --eda-col eda
Check the column names in your own files first (the headers differ between datasets).
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

SACCADE_THRESHOLD_DEG_S = 30.0
MIN_SACCADE_S = 0.008
MIN_FIXATION_S = 0.100
BLINK_MIN_S = 0.050


def _runs(mask):
    """Start and end (exclusive) indices of runs of True."""
    m = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(m)
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def eye_metrics(x, y, hz):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    dt = 1.0 / hz
    valid = np.isfinite(x) & np.isfinite(y)
    dur = len(x) * dt

    # blink-like dropouts: runs of invalid samples at least BLINK_MIN_S long
    s, e = _runs(~valid)
    blinks = int(np.sum((e - s) * dt >= BLINK_MIN_S))

    # interpolate short gaps so velocity is defined, then smooth with a 3-sample mean
    xi = pd.Series(x).interpolate(limit=int(0.1 * hz), limit_area="inside").to_numpy()
    yi = pd.Series(y).interpolate(limit=int(0.1 * hz), limit_area="inside").to_numpy()
    ok = np.isfinite(xi) & np.isfinite(yi)
    k = np.ones(3) / 3
    xs = np.convolve(np.where(ok, xi, 0), k, mode="same")
    ys = np.convolve(np.where(ok, yi, 0), k, mode="same")
    vel = np.hypot(np.gradient(xs, dt), np.gradient(ys, dt))
    vel[~ok] = 0

    sacc = (vel > SACCADE_THRESHOLD_DEG_S) & ok
    s, e = _runs(sacc)
    amps, peaks = [], []
    for a, b in zip(s, e):
        if (b - a) * dt < MIN_SACCADE_S:
            continue
        a0, b0 = max(a - 2, 0), min(b + 2, len(xs) - 1)
        amps.append(np.hypot(xs[b0] - xs[a0], ys[b0] - ys[a0]))
        peaks.append(vel[a:b].max())
    amps, peaks = np.array(amps), np.array(peaks)

    slope = np.nan
    big = amps >= 1.0
    if big.sum() >= 5:
        slope = np.polyfit(np.log10(amps[big]), np.log10(peaks[big]), 1)[0]

    # fixation stability: bivariate contour ellipse area (68%), degrees squared, per fixation
    fs, fe = _runs(ok & ~sacc)
    bceas = []
    for a, b in zip(fs, fe):
        if (b - a) * dt < MIN_FIXATION_S:
            continue
        sx, sy = np.std(xs[a:b]), np.std(ys[a:b])
        if sx > 0 and sy > 0:
            rho = np.corrcoef(xs[a:b], ys[a:b])[0, 1]
            bceas.append(2 * np.pi * 1.14 * sx * sy * np.sqrt(max(0.0, 1 - rho ** 2)))

    return dict(duration_s=dur, data_loss=1 - valid.mean(), blinks_per_min=blinks / dur * 60,
                saccades_per_s=len(amps) / dur,
                mean_amplitude_deg=float(amps.mean()) if len(amps) else np.nan,
                mean_peak_velocity=float(peaks.mean()) if len(peaks) else np.nan,
                main_sequence_slope=slope,
                fixation_bcea_deg2=float(np.median(bceas)) if bceas else np.nan)


def physio_metrics(t, hr=None, eda=None):
    t = np.asarray(t, float)
    out = {}
    if hr is not None:
        hr = np.asarray(hr, float)
        hr = hr[np.isfinite(hr) & (hr > 30) & (hr < 220)]
        out.update(hr_mean_bpm=float(hr.mean()) if len(hr) else np.nan,
                   hr_sd_bpm=float(hr.std(ddof=1)) if len(hr) > 1 else np.nan)
    if eda is not None:
        eda = np.asarray(eda, float)
        good = np.isfinite(eda)
        hz = 1.0 / np.median(np.diff(t[good])) if good.sum() > 2 else np.nan
        peaks, _ = find_peaks(eda[good], prominence=0.05, distance=max(1, int(hz))) if np.isfinite(hz) else ([], None)
        minutes = (t[good][-1] - t[good][0]) / 60 if good.sum() > 2 else np.nan
        out.update(eda_mean_uS=float(np.nanmean(eda)), scr_per_min=len(peaks) / minutes if minutes else np.nan)
    return out


def cohort_flags(df, id_col, z_flag=2.5):
    metrics = [c for c in df.columns if c != id_col and df[c].dtype.kind == "f"]
    z = (df[metrics] - df[metrics].median()) / (1.4826 * (df[metrics] - df[metrics].median()).abs().median())
    z = z.add_suffix("_z")
    flags = (z.abs() > z_flag).apply(lambda r: ", ".join(c[:-2] for c in z.columns if r[c]), axis=1)
    return pd.concat([df, z, flags.rename("unusual_vs_cohort")], axis=1)


# ---------------------------------------------------------------- synthetic demo

def synth_recording(rng, hz=250, seconds=40, slow=1.0, noisy=1.0, return_truth=False):
    """Fixation-saccade sequence following the main sequence; slow > 1 makes saccades slower."""
    dt = 1 / hz
    xs, ys = [], []
    cur = np.zeros(2)
    n_sacc = 0
    while len(xs) * dt < seconds:
        fix = rng.uniform(0.25, 0.5)
        n = int(fix * hz)
        drift = np.cumsum(rng.normal(0, 0.004 * noisy, (n, 2)), axis=0)
        xs.extend(cur[0] + drift[:, 0]); ys.extend(cur[1] + drift[:, 1])
        cur = cur + drift[-1]
        tgt = rng.uniform(-10, 10, 2)
        n_sacc += 1
        amp = np.hypot(*(tgt - cur))
        sd = (0.021 + 0.0022 * amp) * slow
        m = max(int(sd * hz), 3)
        u = np.linspace(0, 1, m)
        w = 3 * u ** 2 - 2 * u ** 3
        xs.extend(cur[0] + (tgt[0] - cur[0]) * w); ys.extend(cur[1] + (tgt[1] - cur[1]) * w)
        cur = tgt
    x = np.array(xs) + rng.normal(0, 0.03 * noisy, len(xs))
    y = np.array(ys) + rng.normal(0, 0.03 * noisy, len(ys))
    for _ in range(rng.integers(3, 8)):
        i = rng.integers(0, len(x) - 40)
        x[i:i + int(0.12 * hz)] = np.nan
        y[i:i + int(0.12 * hz)] = np.nan
    return (x, y, n_sacc) if return_truth else (x, y)


def demo():
    rng = np.random.default_rng(3)
    rows = []
    for i in range(24):
        slow = 1.0 + rng.normal(0, 0.05)
        noisy = 1.0
        if i == 23:
            slow, noisy = 1.7, 2.5  # one deliberately atypical recording
        x, y = synth_recording(rng, slow=slow, noisy=noisy)
        rows.append(dict(id=f"S{i + 1:02d}", **eye_metrics(x, y, 250)))
    out = cohort_flags(pd.DataFrame(rows), "id")
    pd.set_option("display.width", 200)
    cols = ["id", "saccades_per_s", "mean_peak_velocity", "main_sequence_slope", "fixation_bcea_deg2",
            "blinks_per_min", "unusual_vs_cohort"]
    print("SYNTHETIC demo: 24 recordings, the last one made atypical on purpose\n")
    print(out[cols].round(2).tail(6).to_string(index=False))
    print(f"\nRecordings flagged: {(out.unusual_vs_cohort != '').sum()} of {len(out)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--gaze-dir")
    ap.add_argument("--x-col", default="x")
    ap.add_argument("--y-col", default="y")
    ap.add_argument("--hz", type=float, default=250.0)
    ap.add_argument("--physio")
    ap.add_argument("--time-col", default="t")
    ap.add_argument("--hr-col")
    ap.add_argument("--eda-col")
    ap.add_argument("--out", default="metrics.csv")
    a = ap.parse_args()

    if a.demo:
        demo()
        return
    if a.gaze_dir:
        rows = []
        for f in sorted(glob.glob(os.path.join(a.gaze_dir, "**", "*.csv"), recursive=True)):
            d = pd.read_csv(f)
            if a.x_col not in d or a.y_col not in d:
                print(f"skip {f}: columns {list(d.columns)[:8]}...")
                continue
            rows.append(dict(id=os.path.relpath(f, a.gaze_dir), **eye_metrics(d[a.x_col], d[a.y_col], a.hz)))
        res = cohort_flags(pd.DataFrame(rows), "id")
        res.to_csv(a.out, index=False)
        print(f"{len(res)} recordings -> {a.out}; flagged {(res.unusual_vs_cohort != '').sum()}")
    if a.physio:
        d = pd.read_csv(a.physio)
        m = physio_metrics(d[a.time_col], d[a.hr_col] if a.hr_col else None, d[a.eda_col] if a.eda_col else None)
        print(pd.Series(m).round(3).to_string())


if __name__ == "__main__":
    main()
