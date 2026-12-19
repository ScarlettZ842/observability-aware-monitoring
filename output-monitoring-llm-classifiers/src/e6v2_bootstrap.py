"""E6 v2: bootstrap CIs with a fixed window-generation scheme and simultaneous inference.

Fixes relative to e6_ci_power.py (reviewer item 1):
  * Common random numbers: window seed m in {0..M-1} is shared between the point estimate and the
    bootstrap replicates, so point and replicates differ ONLY by the data resampling.
  * Point estimate = mean over M Monte Carlo window draws on the original data (MC SE reported).
  * Replicate b uses window seed m = b mod M and is centred on the point estimate of the same m:
        delta_b = theta*_b - theta_hat_{m(b)}
    Reported: basic (reverse-percentile) 95% CI  [theta_hat - q97.5(delta), theta_hat - q2.5(delta)],
    the bootstrap bias mean(delta), and the plain percentile CI for reference.
  * Simultaneous 95% intervals over the 48 paired differences (MEANCONF minus each label-only
    detector, 4 attacks x 3 alphas x 4 baselines) via the max-|t| bootstrap with bias-centred
    statistics; bias-corrected (primary) and uncorrected intervals both reported.
  * Full bootstrap distribution saved to E6v2_bootstrap_deltas.npz.
"""
import argparse, os, sys
from multiprocessing import Pool
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e7_confidence import load, Pools, feats, Det
from e2_e4_analysis import auroc

DETS = ["L0_MAJ", "L0_JS", "L0_CHI2", "L0_COMBINED", "L3_MEANCONF", "L3_LOWCONF"]
BASES = ["L0_MAJ", "L0_JS", "L0_CHI2", "L0_COMBINED"]
ATTACKS = ["textfooler", "deepwordbug", "injection", "injection_fixed"]
ALPHAS = [0.05, 0.10, 0.20]
G = {}


def resample(df, rng):
    return df.iloc[rng.randint(0, len(df), len(df))]


def estimate(args):
    rep, m = args  # rep = -1 -> original data
    clean, att, splits, seeds, n, n_win = G["data"]
    res = {}
    for s in seeds:
        P = Pools(clean, att, splits, s)
        if rep >= 0:
            rng = np.random.RandomState(1_000_003 * (rep + 1) + s)
            P.cal, P.test = resample(P.cal, rng), resample(P.test, rng)
            P.att = {k: resample(g, rng) for k, g in P.att.items() if k != "injection_fixed"}
            P.att["injection_fixed"] = P.att["injection"]
        P.rng = np.random.RandomState(50_000 + 101 * m + s)  # common random numbers for windows
        W = lambda k, *a, **kw: feats([P.window(n, *a, **kw) for _ in range(k)], P.P0)
        det = Det(W(n_win, "normal", pool="cal"))
        sn, sm = det.scores(W(n_win, "normal")), det.scores(W(n_win, "drift", drift=0.10))
        for a in ATTACKS:
            for al in ALPHAS:
                sp = det.scores(W(n_win, "attack", a, al))
                for d in DETS:
                    res.setdefault((a, al, d), []).append(auroc(sp[d], np.r_[sn[d], sm[d]]))
    out = {k: float(np.mean(v)) for k, v in res.items()}
    for a in ATTACKS:
        for al in ALPHAS:
            for b in BASES:
                out[(a, al, f"DIFF MEANCONF-{b}")] = out[(a, al, "L3_MEANCONF")] - out[(a, al, b)]
    return out


def init(data):
    G["data"] = data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=500); ap.add_argument("--M", type=int, default=10)
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    clean, att, splits = load(a.logs, "qwen2.5-3b")
    seeds = sorted(int(s) for s in splits["pools"])
    data = (clean, att, splits, seeds, 200, 200)
    with Pool(a.procs, initializer=init, initargs=(data,)) as pool:
        points = pool.map(estimate, [(-1, m) for m in range(a.M)])
        print("point estimates done", flush=True)
        reps = []
        for i, r in enumerate(pool.imap(estimate, [(b, b % a.M) for b in range(a.B)], chunksize=5)):
            reps.append(r)
            if (i + 1) % 50 == 0:
                print(f"  bootstrap {i + 1}/{a.B}", flush=True)
    keys = list(points[0])
    theta_m = {k: np.array([p[k] for p in points]) for k in keys}
    theta = {k: theta_m[k].mean() for k in keys}
    delta = {k: np.array([r[k] - theta_m[k][b % a.M] for b, r in enumerate(reps)]) for k in keys}
    rows = []
    for k in keys:
        d = delta[k]
        rows.append({"attack": k[0], "alpha": k[1], "detector": k[2], "estimate": theta[k],
                     "MC_SE": theta_m[k].std(ddof=1) / np.sqrt(a.M), "boot_bias": d.mean(), "boot_SE": d.std(ddof=1),
                     "basic_CI_lo": theta[k] - np.percentile(d, 97.5), "basic_CI_hi": theta[k] - np.percentile(d, 2.5),
                     "pct_CI_lo": theta[k] + np.percentile(d, 2.5), "pct_CI_hi": theta[k] + np.percentile(d, 97.5)})
    t = pd.DataFrame(rows)
    # save the full bootstrap distribution so intervals can be recomputed without re-running
    np.savez(f"{a.out}/E6v2_bootstrap_deltas.npz", keys=np.array([f"{k[0]}|{k[1]}|{k[2]}" for k in keys]),
             delta=np.stack([delta[k] for k in keys], 1), theta=np.array([theta[k] for k in keys]),
             theta_m=np.stack([theta_m[k] for k in keys], 1))
    # simultaneous intervals for the 48 differences, max-|t| with bias-CENTRED bootstrap statistics:
    #   T_b = max_j |(delta_bj - bias_j) / se_j|,  c = q95(T)
    #   bias-corrected simultaneous interval:  (theta_j - bias_j) +/- c * se_j      (primary)
    #   uncorrected simultaneous interval:      theta_j +/- c * se_j                 (reported for comparison)
    dk = [k for k in keys if k[2].startswith("DIFF")]
    D = np.stack([delta[k] for k in dk], 1)
    bias = D.mean(0); se = D.std(0, ddof=1)
    c = np.quantile(np.abs((D - bias) / se).max(1), 0.95)
    th = np.array([theta[k] for k in dk])
    sim_bc = {k: (th[j] - bias[j] - c * se[j], th[j] - bias[j] + c * se[j]) for j, k in enumerate(dk)}
    sim_un = {k: (th[j] - c * se[j], th[j] + c * se[j]) for j, k in enumerate(dk)}
    get = lambda dct, r, i: dct[(r.attack, r.alpha, r.detector)][i] if r.detector.startswith("DIFF") else np.nan
    t["simult95_bc_lo"] = [get(sim_bc, r, 0) for r in t.itertuples()]
    t["simult95_bc_hi"] = [get(sim_bc, r, 1) for r in t.itertuples()]
    t["simult95_unc_lo"] = [get(sim_un, r, 0) for r in t.itertuples()]
    t["simult95_unc_hi"] = [get(sim_un, r, 1) for r in t.itertuples()]
    t.round(4).to_csv(f"{a.out}/E6v2_bootstrap_n200_vs_normal+mild.csv", index=False)
    inside = ((t.estimate >= t.basic_CI_lo) & (t.estimate <= t.basic_CI_hi)).mean()
    d = t[t.detector.str.startswith("DIFF")]
    print(f"max-|t| critical value (bias-centred) = {c:.3f}  (vs 1.96 pointwise)")
    print(f"point estimate inside basic CI: {inside:.3f} of rows; max |bias| = {t.boot_bias.abs().max():.4f}; max MC_SE = {t.MC_SE.max():.4f}")
    print(f"48 differences: pointwise basic-CI lower > 0: {(d.basic_CI_lo > 0).sum()}; "
          f"simultaneous bias-corrected lower > 0: {(d.simult95_bc_lo > 0).sum()}; simultaneous uncorrected lower > 0: {(d.simult95_unc_lo > 0).sum()}")
    print(d.sort_values("simult95_bc_lo").head(8)[["attack", "alpha", "detector", "estimate", "boot_bias", "basic_CI_lo",
          "simult95_bc_lo", "simult95_bc_hi", "simult95_unc_lo"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
