"""E9: Class-Conditional Confidence Monitoring (C3M) with drift-aware triage, with record-level bootstrap CIs.

C3M (Layer 2 of the Observability-Aware Adversarial Monitoring framework):
  r(x)   = c(x) - mu_{yhat(x)}         mu_k estimated on the independent BASE split (benign, predicted class k)
  S(W_t) = - mean_{x in W_t} r(x)       alarm if S > tau_C3M (95th pct of benign CAL windows)
Drift-aware triage (Layer 2 -> Layer 3 hand-off):
  a concurrent label-shift test (chi-square vs P0, threshold = 95th pct of benign CAL windows) tags each C3M alarm
    Tier A ("unexplained confidence anomaly")  : C3M alarm and NO label-shift alarm   -> high priority
    Tier B ("co-occurring class-mix change")   : C3M alarm and label-shift alarm      -> investigate with business context
Reported (n = 200):
  * AUROC of C3M and of mean confidence (negatives: normal + mild drift), 4 attacks x alpha in {.05,.1,.2}
  * C3M / mean-confidence false-alarm rate under drift (average over surging class, and Sci/Tech surge), 3 levels
  * Tier-A rate under drift and under attack
Uncertainty: record-level bootstrap (B) with common random numbers, M Monte-Carlo point draws, basic intervals.
"""
import argparse, os, sys
from multiprocessing import Pool
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e7_confidence import load, feats, K
from e8_classcond_power import PoolsAdj, feats_adj
from e2_e4_analysis import auroc

ATTACKS = ["textfooler", "deepwordbug", "injection", "injection_fixed"]
ALPHAS = [0.05, 0.10, 0.20]
DRIFT = {"mild": 0.10, "moderate": 0.25, "severe": 0.50}
CLS = ["World", "Sports", "Business", "Sci/Tech"]
G = {}


def resample(df, rng):
    return df.iloc[rng.randint(0, len(df), len(df))]


def estimate(args):
    rep, m = args
    clean, att, splits, seeds, n, nw = G["data"]
    acc = {}
    add = lambda k, v: acc.setdefault(k, []).append(v)
    for s in seeds:
        P = PoolsAdj(clean, att, splits, s)
        if rep >= 0:
            rng = np.random.RandomState(7_000_003 * (rep + 1) + s)
            P.cal, P.test = resample(P.cal, rng), resample(P.test, rng)
            P.att = {k: resample(g, rng) for k, g in P.att.items() if k != "injection_fixed"}
            P.att["injection_fixed"] = P.att["injection"]
            # mu_k re-estimated on a resampled BASE split as well
            P.base = resample(P.base, rng)
            P.mu_pred = P.base.groupby("pred").maxp.mean().reindex(range(K)).values
        P.rng = np.random.RandomState(90_000 + 101 * m + s)
        F = lambda ws: feats_adj(ws, P.P0)
        cal = F([P.window(n, "normal", pool="cal") for _ in range(nw)])
        mu_c, sd_c = cal.MEANCONF.mean(), cal.MEANCONF.std() + 1e-9
        mu_a, sd_a = cal.ADJCONF.mean(), cal.ADJCONF.std() + 1e-9

        def sc(df):
            return {"C3M": (mu_a - df.ADJCONF.values) / sd_a, "MEANCONF": (mu_c - df.MEANCONF.values) / sd_c,
                    "CHI2": df.CHI2.values}
        sc_cal = sc(cal)
        thr = {k: np.quantile(v, .95) for k, v in sc_cal.items()}

        def rates(df):
            z = sc(df)
            a_c3m = z["C3M"] > thr["C3M"]; a_chi = z["CHI2"] > thr["CHI2"]
            return z, {"C3M_alarm": a_c3m.mean(), "MEANCONF_alarm": (z["MEANCONF"] > thr["MEANCONF"]).mean(),
                       "TierA": (a_c3m & ~a_chi).mean(), "TierB": (a_c3m & a_chi).mean()}
        zn, rn = rates(F([P.window(n, "normal") for _ in range(nw)]))
        zm, rm = rates(F([P.window(n, "drift", drift=0.10) for _ in range(nw)]))
        for k, v in rn.items():
            add(("normal", "-", k), v)
        for lv, lam in DRIFT.items():
            per = []
            for c in range(K):
                _, r = rates(F([P.drift_class(n, c, lam) for _ in range(nw)]))
                per.append(r)
                if CLS[c] == "Sci/Tech":
                    for k, v in r.items():
                        add((f"drift_{lv}", "Sci/Tech", k), v)
            for k in per[0]:
                add((f"drift_{lv}", "avg", k), float(np.mean([p[k] for p in per])))
        for a in ATTACKS:
            for al in ALPHAS:
                zp, rp = rates(F([P.window(n, "attack", a, al) for _ in range(nw)]))
                for k, v in rp.items():
                    add((a, al, k), v)
                for d in ["C3M", "MEANCONF"]:
                    add((a, al, f"AUROC_{d}"), auroc(zp[d], np.r_[zn[d], zm[d]]))
                add((a, al, "AUROC_C3M-MEANCONF"), acc[(a, al, "AUROC_C3M")][-1] - acc[(a, al, "AUROC_MEANCONF")][-1])
    return {k: float(np.mean(v)) for k, v in acc.items()}


def init(d):
    G["data"] = d


def add_reported_intervals(t):
    """Intervals as reported: percentile for alarm/tier rates, basic for AUROC, both clipped to [0, 1];
    AUROC differences keep the unclipped basic interval. (percentile limits = 2 * estimate - basic limits)"""
    is_auc, is_diff = t.metric.str.startswith("AUROC"), t.metric == "AUROC_C3M-MEANCONF"
    t["int_type"] = np.where(is_auc, "basic", "percentile")
    lo = np.where(is_auc, t.CI_lo, 2 * t.estimate - t.CI_hi)
    hi = np.where(is_auc, t.CI_hi, 2 * t.estimate - t.CI_lo)
    t["lo"] = np.where(is_diff, lo, np.clip(lo, 0, 1)).round(4)
    t["hi"] = np.where(is_diff, hi, np.clip(hi, 0, 1)).round(4)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=200); ap.add_argument("--M", type=int, default=5)
    ap.add_argument("--procs", type=int, default=2); ap.add_argument("--nw", type=int, default=200)
    a = ap.parse_args()
    clean, att, splits = load(a.logs, "qwen2.5-3b")
    seeds = sorted(int(s) for s in splits["pools"])
    data = (clean, att, splits, seeds, 200, a.nw)
    with Pool(a.procs, initializer=init, initargs=(data,)) as pool:
        pts = pool.map(estimate, [(-1, m) for m in range(a.M)])
        print("points done", flush=True)
        reps = []
        for i, r in enumerate(pool.imap(estimate, [(b, b % a.M) for b in range(a.B)], chunksize=4)):
            reps.append(r)
            if (i + 1) % 25 == 0:
                print(f"  bootstrap {i + 1}/{a.B}", flush=True)
    keys = list(pts[0])
    th_m = {k: np.array([p[k] for p in pts]) for k in keys}
    rows = []
    for k in keys:
        th = th_m[k].mean()
        d = np.array([r[k] - th_m[k][b % a.M] for b, r in enumerate(reps)])
        rows.append({"condition": k[0], "level": k[1], "metric": k[2], "estimate": th,
                     "CI_lo": th - np.percentile(d, 97.5), "CI_hi": th - np.percentile(d, 2.5),
                     "MC_SE": th_m[k].std(ddof=1) / np.sqrt(a.M), "boot_bias": d.mean()})
    t = add_reported_intervals(pd.DataFrame(rows).round(4))
    t.to_csv(f"{a.out}/E9_c3m_triage_bootstrap.csv", index=False)
    pd.set_option("display.width", 250)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
