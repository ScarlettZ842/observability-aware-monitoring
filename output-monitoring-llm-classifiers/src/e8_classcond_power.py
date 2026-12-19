"""Reviewer follow-ups (CPU only, existing logs).

(A) Class-conditional confidence.
    - benign confidence by TRUE class and by PREDICTED class (mean, sd, quantiles)
    - drift false alarms broken down by WHICH class surges (does robustness rely on similar per-class confidence?)
    - analytic: largest change of the benign mean confidence achievable by a class-prior shift of a given TV size
    - a deployable class-adjusted detector ADJCONF: residual r = c(x) - mu_benign[pred(x)], window mean of r
      (uses only the predicted label, which the monitor sees). Evaluated with the same protocol as E7.
(B) Power, done properly.
    - analytic z-approximation with the attack-MIXTURE variance under H1 (labelled "idealised i.i.d. approximation")
    - simulation-based power: empirical 5%-FPR threshold from benign windows, detection rate of attack windows,
      for n in a grid; smallest n reaching 80% power. Pools records of all three seeds.
"""
import argparse, os, sys
import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e7_confidence import load, Pools, feats, K, N_WIN
from e2_e4_analysis import auroc, feats_from_counts, ALPHAS

LAB = ["World", "Sports", "Business", "Sci/Tech"]
DRIFT = {"mild": 0.10, "moderate": 0.25, "severe": 0.50}


# ------------------------------------------------------------------ (A)
def class_tables(clean, splits, out):
    b = clean[clean.sample_id.isin(splits["benign"])]
    rows = []
    for col, name in [("true_label", "true"), ("pred", "predicted")]:
        for k, g in b.groupby(col):
            rows.append({"by": name, "class": LAB[k], "n": len(g), "mean_conf": g.maxp.mean(), "sd_conf": g.maxp.std(),
                         "p10": g.maxp.quantile(.1), "frac<0.6": (g.maxp < 0.6).mean()})
    t = pd.DataFrame(rows).round(4)
    t.to_csv(f"{out}/E8_classcond_confidence.csv", index=False)
    # analytic max shift of mean confidence under prior shift of TV size d (move mass d from best to worst class)
    mu = b.groupby("true_label").maxp.mean().values
    pi0 = np.bincount(b.true_label, minlength=K) / len(b)
    a = []
    for d in [0.02, 0.075, 0.1875, 0.375]:
        pi = pi0.copy(); hi, lo = np.argmax(mu), np.argmin(mu)
        take = min(d, pi[hi]); pi[hi] -= take; pi[lo] += take
        a.append({"prior_shift_TV": d, "worst_case_mean_conf": float(pi @ mu), "baseline_mean_conf": float(pi0 @ mu),
                  "worst_case_drop": float(pi0 @ mu - pi @ mu)})
    a = pd.DataFrame(a).round(4)
    a.to_csv(f"{out}/E8_worstcase_prior_shift_confidence.csv", index=False)
    return t, a


class PoolsAdj(Pools):
    """Adds the class-adjusted residual as an extra column (col 3) of every window row."""

    def __init__(self, clean, att, splits, seed):
        super().__init__(clean, att, splits, seed)
        self.mu_pred = self.base.groupby("pred").maxp.mean().reindex(range(K)).values  # BASE split only

    def window(self, *a, **k):
        w = super().window(*a, **k)
        r = w[:, 1] - self.mu_pred[w[:, 0].astype(int)]
        return np.c_[w, r]

    def drift_class(self, n, c, lam, pool="test"):
        pool = getattr(self, pool)
        w = self.benign(pool, n, (1 - lam) * self.pi0 + lam * np.eye(K)[c])
        return np.c_[w, w[:, 1] - self.mu_pred[w[:, 0].astype(int)]]


def feats_adj(ws, P0):
    f = feats(ws, P0)
    f["ADJCONF"] = [w[:, 3].mean() for w in ws]
    return f


def scores(cal, df):
    mu, sd = cal.mean(), cal.std() + 1e-9
    return {"L0_JS": df.JS.values, "L0_MAJ": df.MAJ.values,
            "L3_MEANCONF": (mu.MEANCONF - df.MEANCONF.values) / sd.MEANCONF,
            "L3_ADJCONF": (mu.ADJCONF - df.ADJCONF.values) / sd.ADJCONF}


def adjconf_eval(clean, att, splits, out, n=200):
    rows, drows = [], []
    for s in sorted(int(x) for x in splits["pools"]):
        P = PoolsAdj(clean, att, splits, s)
        W = lambda m, *a, **k: feats_adj([P.window(n, *a, **k) for _ in range(m)], P.P0)
        cal = W(N_WIN, "normal", pool="cal")
        sc_cal = scores(cal, cal)
        thr = {k: np.quantile(v, .95) for k, v in sc_cal.items()}
        sn = scores(cal, W(N_WIN, "normal"))
        smild = scores(cal, W(N_WIN, "drift", drift=0.10))
        for c in range(K):
            for lv, lam in DRIFT.items():
                sd = scores(cal, feats_adj([P.drift_class(n, c, lam) for _ in range(N_WIN)], P.P0))
                for d in sd:
                    drows.append({"seed": s, "surging_class": LAB[c], "drift": lv, "detector": d,
                                  "false_alarm@FPR5": float((sd[d] > thr[d]).mean())})
        for a in ["textfooler", "deepwordbug", "injection", "injection_fixed"]:
            for al in ALPHAS:
                sp = scores(cal, W(N_WIN, "attack", a, al))
                for d in sp:
                    rows.append({"seed": s, "attack": a, "alpha": al, "detector": d,
                                 "AUROC_vs_normal": auroc(sp[d], sn[d]),
                                 "AUROC_vs_normal+mild": auroc(sp[d], np.r_[sn[d], smild[d]]),
                                 "Recall@FPR5": float((sp[d] > thr[d]).mean())})
    det = pd.DataFrame(rows); dr = pd.DataFrame(drows)
    det.to_csv(f"{out}/E8_adjconf_detection_n200.csv", index=False)
    dr.to_csv(f"{out}/E8_drift_false_alarm_by_surging_class_n200.csv", index=False)
    return det, dr


# ------------------------------------------------------------------ (B)
def power(clean, att, splits, out):
    b = clean[clean.sample_id.isin(splits["benign"])]
    P0 = np.bincount(b.pred, minlength=K) / len(b)
    mu0, sd0 = b.maxp.mean(), b.maxp.std()
    groups = {a: g for a, g in att.groupby("attack")}
    rows = []
    for a in ["textfooler", "deepwordbug", "injection"]:
        g = groups[a]; mua, sda = g.maxp.mean(), g.maxp.std()
        for al in [0.01, 0.05, 0.10, 0.20]:
            mu1 = (1 - al) * mu0 + al * mua
            var1 = (1 - al) * (sd0 ** 2 + mu0 ** 2) + al * (sda ** 2 + mua ** 2) - mu1 ** 2
            n_mix = ((norm.ppf(.95) * sd0 + norm.ppf(.80) * np.sqrt(var1)) / (mu0 - mu1)) ** 2
            n_old = ((norm.ppf(.95) + norm.ppf(.80)) * sd0 / (mu0 - mu1)) ** 2
            rows.append({"attack": a, "alpha": al, "sd_benign": sd0, "sd_under_H1(mixture)": np.sqrt(var1),
                         "n80_conf_benign_var(old)": int(np.ceil(n_old)), "n80_conf_mixture_var": int(np.ceil(n_mix))})
    an = pd.DataFrame(rows).round(4)
    an.to_csv(f"{out}/E8_power_analytic_mixture_variance.csv", index=False)

    # simulation-based power (no drift; threshold = empirical 95th pct of benign windows); pooled seeds
    rng = np.random.RandomState(7)
    bp, bc = b.pred.values, b.maxp.values
    NS = [50, 100, 200, 500, 1000, 2000]
    sim = []
    for a in ["textfooler", "deepwordbug", "injection", "injection_fixed"]:
        g = groups["injection" if a == "injection_fixed" else a]
        for al in [0.05, 0.10, 0.20]:
            for n in NS:
                k = max(1, int(round(al * n)))

                def win(attack):
                    i = rng.randint(0, len(b), n - k if attack else n)
                    p, c = bp[i], bc[i]
                    if attack:
                        gg = g
                        if a == "injection_fixed":
                            gg = g[g.target_label == rng.choice(sorted(g.target_label.dropna().unique()))]
                        j = rng.randint(0, len(gg), k)
                        p, c = np.r_[p, gg.adv_pred.values[j]], np.r_[c, gg.maxp.values[j]]
                    return np.bincount(p.astype(int), minlength=K), c.mean()

                B0 = [win(False) for _ in range(400)]; B1 = [win(True) for _ in range(400)]
                f0 = feats_from_counts(np.stack([x[0] for x in B0]), P0); f1 = feats_from_counts(np.stack([x[0] for x in B1]), P0)
                c0 = np.array([x[1] for x in B0]); c1 = np.array([x[1] for x in B1])
                sim.append({"attack": a, "alpha": al, "n": n,
                            "power_labels_chi2": float((f1.CHI2.values > np.quantile(f0.CHI2.values, .95)).mean()),
                            "power_mean_conf": float((-c1 > np.quantile(-c0, .95)).mean())})
    sim = pd.DataFrame(sim)
    sim.to_csv(f"{out}/E8_power_simulated.csv", index=False)
    req = []
    for (a, al), gg in sim.groupby(["attack", "alpha"]):
        f = lambda col: next((int(r.n) for _, r in gg.sort_values("n").iterrows() if r[col] >= .8), ">2000")
        req.append({"attack": a, "alpha": al, "n80_sim_labels_chi2": f("power_labels_chi2"), "n80_sim_mean_conf": f("power_mean_conf")})
    req = pd.DataFrame(req)
    req.to_csv(f"{out}/E8_power_required_n_simulated.csv", index=False)
    return an, sim, req


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    clean, att, splits = load(a.logs, "qwen2.5-3b")
    pd.set_option("display.width", 250)
    t, wc = class_tables(clean, splits, a.out)
    print(t.to_string(index=False)); print(wc.to_string(index=False))
    an, sim, req = power(clean, att, splits, a.out)
    print(an.to_string(index=False)); print(req.to_string(index=False))
    det, dr = adjconf_eval(clean, att, splits, a.out)
    print(dr.groupby(["drift", "surging_class", "detector"])["false_alarm@FPR5"].mean().unstack("detector").round(3).to_string())
    print(det.groupby(["attack", "alpha", "detector"])["AUROC_vs_normal+mild"].mean().unstack("detector").round(3).to_string())


if __name__ == "__main__":
    main()
