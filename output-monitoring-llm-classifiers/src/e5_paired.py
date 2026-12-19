"""E7-Paired and E5' (CPU only, existing logs).

E7-Paired: for every attacked article, confidence before vs after attack (same sample_id),
           split by attack and success; bootstrap 95% CIs over articles.
           Also compares the attacked articles' CLEAN confidence with clean-correct benign traffic
           (selection-bias check: are attacked articles intrinsically low-confidence?).

E5' (observational equivalence): a benign class-prior shift pi changes the predicted-label
     distribution to  P(pi) = pi^T C  (C = row-normalised clean confusion matrix, true -> pred).
     For an attacked window with expected prediction distribution
         P_att(alpha) = (1-alpha) P0 + alpha Q_attack,
     find the class prior pi* in the simplex minimising ||pi^T C - P_att||_2.
     If the residual ~ 0, the attack is label-observationally equivalent to a benign prior shift
     of size TV(pi*, pi0). We then compare the *confidence* each scenario predicts:
         benign shift:  E[conf] = sum_k pi*_k * E[conf | true=k]   (benign class-conditional)
         attack:        E[conf] = (1-alpha) E_benign[conf] + alpha E_attack[conf]
"""
import argparse, json, glob, os, sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e7_confidence import load, K

ATT = ["textfooler", "deepwordbug", "injection"]


def boot_ci(x, B=2000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.RandomState(seed)
    m = np.array([x[rng.randint(0, len(x), len(x))].mean() for _ in range(B)])
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def paired(clean, att, splits, out):
    cmap = clean.set_index("sample_id").maxp
    att = att.copy()
    att["clean_maxp"] = att.sample_id.map(cmap)
    att["delta"] = att.maxp - att.clean_maxp
    rows = []
    for (a, ok), g in att.groupby(["attack", "success"]):
        m, lo, hi = boot_ci(g.delta)
        rows.append({"attack": a, "success": ok, "n": len(g), "clean_conf": g.clean_maxp.mean(),
                     "adv_conf": g.maxp.mean(), "delta_mean": m, "delta_CI_lo": lo, "delta_CI_hi": hi,
                     "frac_conf_dropped_>0.2": (g.delta < -0.2).mean()})
    b = clean[clean.sample_id.isin(splits["benign"]) & (clean.pred == clean.true_label)]
    attacked_ids = att.sample_id.unique()
    a_clean = clean[clean.sample_id.isin(attacked_ids)]
    mb, lb, hb = boot_ci(b.maxp)
    ma, la, ha = boot_ci(a_clean.maxp)
    rows.append({"attack": "SELECTION CHECK: benign clean-correct", "success": None, "n": len(b),
                 "clean_conf": mb, "adv_conf": np.nan, "delta_mean": np.nan, "delta_CI_lo": lb, "delta_CI_hi": hb})
    rows.append({"attack": "SELECTION CHECK: attacked articles before attack", "success": None, "n": len(a_clean),
                 "clean_conf": ma, "adv_conf": np.nan, "delta_mean": np.nan, "delta_CI_lo": la, "delta_CI_hi": ha})
    t = pd.DataFrame(rows).round(4)
    t.to_csv(f"{out}/E7_paired_confidence.csv", index=False)
    return t


def simplex_fit(C, target, pi0):
    cons = ({"type": "eq", "fun": lambda p: p.sum() - 1},)
    r = minimize(lambda p: ((p @ C - target) ** 2).sum(), pi0, bounds=[(0, 1)] * K, constraints=cons,
                 method="SLSQP", options={"ftol": 1e-14, "maxiter": 500})
    return r.x


def e5(clean, att, splits, out):
    rows = []
    for s in sorted(int(x) for x in splits["pools"]):
        rng = np.random.RandomState(100 + s)
        benign = np.array(splits["benign"]); rng.shuffle(benign)
        base = clean.set_index("sample_id").loc[benign[: int(.4 * len(benign))]]
        C = pd.crosstab(base.true_label, base.pred).reindex(index=range(K), columns=range(K), fill_value=0).values.astype(float)
        C = C / C.sum(1, keepdims=True)
        pi0 = np.bincount(base.true_label, minlength=K) / len(base)
        P0 = pi0 @ C
        conf_k = base.groupby("true_label").maxp.mean().reindex(range(K)).values
        conf0 = base.maxp.mean()
        for a in ATT:
            g = att[(att.attack == a) & (att.seed == s)]
            Q = np.bincount(g.adv_pred, minlength=K) / len(g)
            for al in (0.05, 0.1, 0.2, 0.5):
                P_att = (1 - al) * P0 + al * Q
                pi = simplex_fit(C, P_att, pi0)
                resid_tv = 0.5 * np.abs(pi @ C - P_att).sum()
                rows.append({"seed": s, "attack": a, "alpha": al,
                             "TV(P_att,P0)": 0.5 * np.abs(P_att - P0).sum(),
                             "residual_TV_after_fit": resid_tv,
                             "equiv_prior_shift_TV(pi*,pi0)": 0.5 * np.abs(pi - pi0).sum(),
                             **{f"pi*_{k}": pi[k] for k in range(K)},
                             "conf_if_benign_shift": float(pi @ conf_k),
                             "conf_if_attack": float((1 - al) * conf0 + al * g.maxp.mean()),
                             "conf_benign_baseline": conf0})
    df = pd.DataFrame(rows)
    df["conf_gap"] = df.conf_if_benign_shift - df.conf_if_attack
    df.to_csv(f"{out}/E5_observational_equivalence.csv", index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    clean, att, splits = load(a.logs, "qwen2.5-3b")
    pd.set_option("display.width", 250)
    print(paired(clean, att, splits, a.out).to_string(index=False))
    df = e5(clean, att, splits, a.out)
    print(df.groupby(["attack", "alpha"])[["TV(P_att,P0)", "residual_TV_after_fit", "equiv_prior_shift_TV(pi*,pi0)",
                                           "pi*_0", "conf_if_benign_shift", "conf_if_attack", "conf_gap"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
