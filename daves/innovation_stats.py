#!/usr/bin/env python3
"""
Statistics for the extended contributions, from results/innov_points.csv (see daves.innovations).

  C1  paired comparison of the spatial prior against the wide prior: trials, RMSE, bias, AUC (bootstrap CIs)
  C2  accuracy against number of points tested, and a sequential stopping rule (split-sample calibrated)
  C3  calibration of the posterior-based standard error of mean sensitivity and risk-coverage of deferral

Writes c1_paired.csv, c2_curve.csv, c2_sequential.csv, c3_calibration.csv, c3_risk_coverage.csv to --outdir.

Usage:
    python -m daves.innovation_stats --outdir results
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

from daves.replay_uwhvf import roc, sens_at_spec

SEC_PER_TRIAL = 1.8
N_PTS = 54


def eye_table(pts, variant):
    d = pts[pts.variant == variant].sort_values(["eye", "k"])
    out = {}
    for eye, g in d.groupby("eye"):
        e = g.est_db.to_numpy() - g.truth_db.to_numpy()
        out[eye] = dict(label=int(g.label.iloc[0]), est=g.est_db.to_numpy(), sd=g.sd_db.to_numpy(),
                        pres=g.presented.to_numpy(), acc=g.accepted.to_numpy(), truth=g.truth_db.to_numpy(),
                        rmse=float(np.sqrt((e ** 2).mean())))
    return out


def arrays(T):
    eyes = sorted(T)
    return (eyes, np.array([T[e]["label"] for e in eyes]), np.stack([T[e]["est"] for e in eyes]),
            np.stack([T[e]["sd"] for e in eyes]), np.stack([T[e]["pres"] for e in eyes]),
            np.stack([T[e]["acc"] for e in eyes]), np.stack([T[e]["truth"] for e in eyes]))


def ci(x):
    return np.percentile(x, [2.5, 97.5])


def c1_paired(Tb, Ts, n_boot=2000, seed=3):
    eb, yb, Eb, Sb, Pb, Ab, Tr = arrays(Tb)
    es, ys, Es, Ss, Ps, As, _ = arrays(Ts)
    assert eb == es
    rng = np.random.default_rng(seed)
    n = len(eb)
    idx = rng.integers(0, n, (n_boot, n))
    cols = {"point_rmse_db": (np.sqrt(((Eb - Tr) ** 2).mean(1)), np.sqrt(((Es - Tr) ** 2).mean(1))),
            "bias_db": ((Eb - Tr).mean(1), (Es - Tr).mean(1)),
            "trials_per_eye": (Pb.sum(1).astype(float), Ps.sum(1).astype(float)),
            "test_time_s": (Pb.sum(1) * SEC_PER_TRIAL, Ps.sum(1) * SEC_PER_TRIAL)}
    rows = []
    for name, (a, b) in cols.items():
        d = a - b
        bs = np.array([(a[i].mean(), b[i].mean(), d[i].mean()) for i in idx])
        w = stats.wilcoxon(a, b).pvalue if np.any(d != 0) else np.nan
        rows.append(dict(metric=name, base=a.mean(), base_lo=ci(bs[:, 0])[0], base_hi=ci(bs[:, 0])[1],
                         spatial=b.mean(), spatial_lo=ci(bs[:, 1])[0], spatial_hi=ci(bs[:, 1])[1],
                         diff=d.mean(), diff_lo=ci(bs[:, 2])[0], diff_hi=ci(bs[:, 2])[1], wilcoxon_p=w))
    sa, sb = -Eb.mean(1), -Es.mean(1)
    dd = []
    for i in idx[:1000]:
        if yb[i].min() == yb[i].max():
            continue
        dd.append(roc(yb[i], sb[i])[2] - roc(yb[i], sa[i])[2])
    dd = np.array(dd)
    rows.append(dict(metric="auc", base=roc(yb, sa)[2], spatial=roc(yb, sb)[2], diff=roc(yb, sb)[2] - roc(yb, sa)[2],
                     diff_lo=ci(dd)[0], diff_hi=ci(dd)[1]))
    rows.append(dict(metric="sens_at_90_spec", base=sens_at_spec(yb, sa), spatial=sens_at_spec(yb, sb)))
    return pd.DataFrame(rows)


def c2_curve(T, ks=(3, 6, 9, 12, 18, 27, 36, 54)):
    eyes, y, E, S, P, A, Tr = arrays(T)
    cum = np.cumsum(P, axis=1)
    rows = []
    for k in ks:
        ms = E[:, :k].mean(1)
        rows.append(dict(points=k, mean_trials=cum[:, k - 1].mean(), mean_time_s=cum[:, k - 1].mean() * SEC_PER_TRIAL,
                         auc=roc(y, -ms)[2], sens_at_90_spec=sens_at_spec(y, -ms)))
    return pd.DataFrame(rows)


def stop_decisions(E, P, tau, z, k_min, k_min_normal=None):
    """Per eye: (decision abnormal?, points used, trials used). Rule: stop when |MS_k - tau| > z * SE_k.
    A stop on the normal side (MS_k above tau) is allowed only from k_min_normal points (default: k_min)."""
    k_min_normal = k_min if k_min_normal is None else k_min_normal
    n, m = E.shape
    cum = np.cumsum(P, axis=1)
    dec = np.zeros(n, bool); used = np.full(n, m); trials = cum[:, -1].copy()
    csum, csq = np.cumsum(E, axis=1), np.cumsum(E ** 2, axis=1)
    for i in range(n):
        for k in range(k_min, m):
            ms = csum[i, k - 1] / k
            var = max(csq[i, k - 1] / k - ms ** 2, 0.0) * k / (k - 1)
            se = np.sqrt(var / k * (1 - k / m))
            low = ms < tau
            if abs(ms - tau) > z * se and (low or k >= k_min_normal):
                dec[i], used[i], trials[i] = low, k, cum[i, k - 1]
                break
        else:
            dec[i] = E[i].mean() < tau
    return dec, used, trials


def c2_sequential(T, zs=(2.0, 2.5, 3.0), k_min=6, n_splits=200, seed=5, k_min_normal=None, label="symmetric"):
    eyes, y, E, S, P, A, Tr = arrays(T)
    rng = np.random.default_rng(seed)
    rows = []
    for z in zs:
        res = []
        for _ in range(n_splits):
            cal = np.zeros(len(y), bool)
            for c in (0, 1):
                ids = np.flatnonzero(y == c); cal[rng.choice(ids, len(ids) // 2, replace=False)] = True
            tau = np.percentile(E[cal & (y == 0)].mean(1), 10)           # 90% specificity on the calibration half
            te = ~cal
            full = E[te].mean(1) < tau
            dec, used, trials = stop_decisions(E[te], P[te], tau, z, k_min, k_min_normal)
            yt = y[te]
            res.append(dict(sens=dec[yt == 1].mean(), spec=1 - dec[yt == 0].mean(),
                            sens_full=full[yt == 1].mean(), spec_full=1 - full[yt == 0].mean(),
                            agree=(dec == full).mean(), points=used.mean(), trials=trials.mean(),
                            full_trials=P[te].sum(1).mean()))
        r = pd.DataFrame(res).mean()
        sd = pd.DataFrame(res).std()
        rows.append(dict(rule=label, k_min=k_min, k_min_normal=k_min if k_min_normal is None else k_min_normal, z=z, sens=r.sens, sens_sd=sd.sens, spec=r.spec, spec_sd=sd.spec, sens_full=r.sens_full,
                         spec_full=r.spec_full, agreement_with_full=r.agree, mean_points=r.points,
                         mean_time_s=r.trials * SEC_PER_TRIAL, full_time_s=r.full_trials * SEC_PER_TRIAL,
                         time_saved_pct=100 * (1 - r.trials / r.full_trials)))
    return pd.DataFrame(rows)


def c3_calibration(T):
    eyes, y, E, S, P, A, Tr = arrays(T)
    ms, ms_true = E.mean(1), Tr.mean(1)
    se = np.sqrt((S ** 2).sum(1)) / N_PTS                               # posterior-based SE of the mean
    err = ms - ms_true
    disc = 1 - A.sum(1) / P.sum(1)
    inside = np.abs(err) <= 1.96 * se
    # coverage of a more honest interval: inflate by the factor that makes coverage 95% (reported, not hidden)
    infl = float(np.quantile(np.abs(err) / se, 0.95) / 1.96)
    rho = stats.spearmanr(se, np.abs(err))
    return pd.DataFrame([dict(mean_se_db=se.mean(), mean_abs_err_db=np.abs(err).mean(), nominal=0.95,
                              actual_coverage=inside.mean(), inflation_for_95=infl,
                              spearman_se_abs_err=rho.statistic, spearman_p=rho.pvalue,
                              mean_discard_rate=disc.mean())])


def c3_conformal(T, alphas=(0.10, 0.05), n_splits=500, seed=11):
    """Split-conformal interval for the eye's mean sensitivity: estimate +/- q, q = (1-alpha) quantile of |error|
    on a calibration half (finite-sample corrected). Also: defer when the interval contains tau."""
    eyes, y, E, S, P, A, Tr = arrays(T)
    ms, tr = E.mean(1), Tr.mean(1)
    err = np.abs(ms - tr)
    rng = np.random.default_rng(seed)
    rows = []
    for al in alphas:
        cov, wid, dec_frac, err_dec, err_all = [], [], [], [], []
        for _ in range(n_splits):
            cal = np.zeros(len(y), bool)
            for c in (0, 1):
                ids = np.flatnonzero(y == c); cal[rng.choice(ids, len(ids) // 2, replace=False)] = True
            n = cal.sum()
            q = np.quantile(err[cal], min(1.0, np.ceil((n + 1) * (1 - al)) / n))
            te = ~cal
            cov.append((err[te] <= q).mean()); wid.append(2 * q)
            tau = np.percentile(ms[cal & (y == 0)], 10)
            decided = np.abs(ms[te] - tau) > q
            wrong = (ms[te] < tau) != (y[te] == 1)
            dec_frac.append(decided.mean()); err_dec.append(wrong[decided].mean()); err_all.append(wrong.mean())
        rows.append(dict(alpha=al, nominal=1 - al, coverage=np.mean(cov), coverage_sd=np.std(cov), interval_width_db=np.mean(wid),
                         decided_fraction=np.mean(dec_frac), error_decided=np.mean(err_dec), error_all=np.mean(err_all)))
    return pd.DataFrame(rows)


def c3_risk_coverage(T, coverages=(1.0, 0.9, 0.8, 0.7, 0.6, 0.5), n_splits=200, seed=9):
    """Defer the eyes whose decision is least secure. Score A = |MS - tau| / SE (uncertainty-aware);
    score B = |MS - tau| alone (distance only). Error = misclassification against the proxy label."""
    eyes, y, E, S, P, A, Tr = arrays(T)
    ms = E.mean(1); se = np.sqrt((S ** 2).sum(1)) / N_PTS
    rng = np.random.default_rng(seed)
    acc = {(c, s): [] for c in coverages for s in "AB"}
    for _ in range(n_splits):
        cal = np.zeros(len(y), bool)
        for c in (0, 1):
            ids = np.flatnonzero(y == c); cal[rng.choice(ids, len(ids) // 2, replace=False)] = True
        tau = np.percentile(ms[cal & (y == 0)], 10)
        te = ~cal
        wrong = (ms[te] < tau) != (y[te] == 1)
        for s, score in (("A", np.abs(ms[te] - tau) / se[te]), ("B", np.abs(ms[te] - tau))):
            order = np.argsort(-score)
            for c in coverages:
                keep = order[: max(1, int(round(c * te.sum())))]
                acc[(c, s)].append(wrong[keep].mean())
    rows = [dict(coverage=c, error_uncertainty_aware=np.mean(acc[(c, "A")]), error_distance_only=np.mean(acc[(c, "B")]))
            for c in coverages]
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default="results")
    a = ap.parse_args()
    pts = pd.read_csv(os.path.join(a.outdir, "innov_points.csv"))
    Tb, Ts = eye_table(pts, "base"), eye_table(pts, "spatial")
    pd.set_option("display.width", 220)
    outs = {"c1_paired": c1_paired(Tb, Ts),
            "c2_curve_base": c2_curve(Tb), "c2_curve_spatial": c2_curve(Ts),
            "c2_sequential": pd.concat([c2_sequential(Ts, label="symmetric"),
                                        c2_sequential(Ts, zs=(3.0,), k_min=6, k_min_normal=27, label="abnormal-early"),
                                        c2_sequential(Ts, zs=(3.0,), k_min=12, k_min_normal=27, label="abnormal-early, k0=12")]),
            "c3_conformal": c3_conformal(Ts),
            "c3_calibration": c3_calibration(Ts), "c3_risk_coverage": c3_risk_coverage(Ts)}
    for name, t in outs.items():
        t.to_csv(os.path.join(a.outdir, name + ".csv"), index=False)
        print(f"\n{name}\n", t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
