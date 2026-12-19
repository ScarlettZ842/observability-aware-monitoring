"""E7-L3: does adding per-request confidence (Level 3) to label-only monitoring (Level 0) help?

Same splits / window construction / thresholds / drift model as E2 (e2_e4_analysis.py):
benign pool split per seed into BASE (P0, conf baseline) / CAL (benign-only thresholds) / TEST.
Confidence = max of the 4-label renormalised probabilities returned with each prediction.

Usage: python e7_confidence.py --logs <e1_logs dir> --out <results dir>
"""
import argparse, json, glob, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e2_e4_analysis import feats_from_counts, auroc, K, ALPHAS, NS, DRIFT_LAMBDAS

ATTACKS = ["textfooler", "deepwordbug", "injection", "injection_fixed"]
TAU = 0.6          # "low-confidence" threshold on max label probability (fixed a priori)
N_WIN = 300


def entropy_rows(P):
    P = np.clip(P, 1e-12, 1)
    return -(P * np.log(P)).sum(1) / np.log(K)


def load(d, model):
    c = pd.read_csv(f"{d}/clean_{model}.csv")
    P = c[[f"p{k}" for k in range(K)]].values
    c["maxp"], c["ent"] = P.max(1), entropy_rows(P)
    att = pd.DataFrame([json.loads(l) for f in glob.glob(f"{d}/attacks_{model}_*.jsonl") for l in open(f)
                        if l.strip().endswith("}")])
    att = att[att.status != "Error"].reset_index(drop=True)
    A = np.array(att.adv_probs.tolist())
    att["maxp"], att["ent"] = A.max(1), entropy_rows(A)
    return c, att, json.load(open(f"{d}/splits.json"))


class Pools:
    """Mirror of e2_e4_analysis.Pools, but windows carry (pred, maxp, ent)."""

    def __init__(self, clean, att, splits, seed):
        rng = np.random.RandomState(100 + seed)
        benign = np.array(splits["benign"])
        benign = benign[np.isin(benign, clean.sample_id.values)]
        rng.shuffle(benign)
        a, b = int(.4 * len(benign)), int(.7 * len(benign))
        cp = clean.set_index("sample_id")
        self.base, self.cal, self.test = cp.loc[benign[:a]], cp.loc[benign[a:b]], cp.loc[benign[b:]]
        self.P0 = np.bincount(self.base.pred.values, minlength=K) / len(self.base)
        self.pi0 = np.bincount(self.base.true_label.values, minlength=K) / len(self.base)
        self.att = {k: g for k, g in att[att.seed == seed].groupby("attack")}
        self.att["injection_fixed"] = self.att["injection"]
        self.rng = rng

    def _rows(self, df, idx):
        return np.c_[df.pred.values[idx] if "pred" in df else df.adv_pred.values[idx], df.maxp.values[idx], df.ent.values[idx]]

    def benign(self, pool, n, prior=None):
        if prior is None:
            return self._rows(pool, self.rng.randint(0, len(pool), n))
        out = []
        for c, m in enumerate(self.rng.multinomial(n, prior)):
            sub = pool[pool.true_label.values == c]
            if m:
                out.append(self._rows(sub, self.rng.randint(0, len(sub), m)))
        return np.vstack(out)

    def attack(self, a, k):
        g = self.att[a]
        if a == "injection_fixed":
            g0 = self.att["injection"]
            g = g0[g0.target_label == self.rng.choice(sorted(g0.target_label.dropna().unique().astype(int)))]
        idx = self.rng.randint(0, len(g), k)
        return np.c_[g.adv_pred.values[idx], g.maxp.values[idx], g.ent.values[idx]]

    def window(self, n, kind, a=None, alpha=0.0, drift=None, pool="test"):
        pool = getattr(self, pool)
        if kind == "normal":
            return self.benign(pool, n)
        if kind == "drift":
            c = self.rng.randint(K)
            return self.benign(pool, n, (1 - drift) * self.pi0 + drift * np.eye(K)[c])
        k = max(1, int(round(alpha * n)))
        return np.vstack([self.benign(pool, n - k), self.attack(a, k)])


def feats(windows, P0):
    C = np.stack([np.bincount(w[:, 0].astype(int), minlength=K) for w in windows])
    f = feats_from_counts(C, P0)
    f["MEANCONF"] = [w[:, 1].mean() for w in windows]
    f["LOWCONF"] = [(w[:, 1] < TAU).mean() for w in windows]
    f["MEANENT"] = [w[:, 2].mean() for w in windows]
    return f


L0 = ["H", "JS", "HHI"]                       # label-only combined (as in E2)
L3 = ["H", "JS", "HHI", "MEANCONF", "LOWCONF"]  # labels + confidence


class Det:
    def __init__(self, cal):
        self.mu = {k: cal[k].mean() for k in cal}
        self.sd = {k: cal[k].std() + 1e-9 for k in cal}
        self.fit = {}
        for name, cols in [("L0_COMBINED", L0), ("L3_COMBINED", L3)]:
            X = cal[cols].values
            self.fit[name] = (cols, X.mean(0), np.linalg.pinv(np.cov(X.T) + 1e-9 * np.eye(len(cols))))
        sc = self.scores(cal)
        self.thr = {k: {f: np.quantile(v, 1 - f) for f in (0.01, 0.05)} for k, v in sc.items()}

    def scores(self, df):
        out = {"L0_JS": df.JS.values, "L0_CHI2": df.CHI2.values, "L0_MAJ": df.MAJ.values,
               # one-sided: attacks lower confidence / raise low-confidence share
               "L3_MEANCONF": (self.mu["MEANCONF"] - df.MEANCONF.values) / self.sd["MEANCONF"],
               "L3_LOWCONF": df.LOWCONF.values}
        for name, (cols, mu, ic) in self.fit.items():
            D = df[cols].values - mu
            out[name] = np.einsum("ij,jk,ik->i", D, ic, D)
        return out


def run(clean, att, splits, seeds):
    rows = []
    for s in seeds:
        P = Pools(clean, att, splits, s)
        for n in NS:
            W = lambda m, *a, **k: feats([P.window(n, *a, **k) for _ in range(m)], P.P0)
            det = Det(W(N_WIN, "normal", pool="cal"))
            sn = det.scores(W(N_WIN, "normal"))
            sd = {lv: det.scores(W(N_WIN, "drift", drift=l)) for lv, l in DRIFT_LAMBDAS.items()}
            for a in ATTACKS:
                for al in ALPHAS:
                    sp = det.scores(W(N_WIN, "attack", a, al))
                    for name in sp:
                        r = {"seed": s, "n": n, "attack": a, "alpha": al, "detector": name,
                             "AUROC_vs_normal": auroc(sp[name], sn[name]),
                             "AUROC_vs_normal+mild": auroc(sp[name], np.r_[sn[name], sd["mild"][name]]),
                             "Recall@FPR5": float((sp[name] > det.thr[name][0.05]).mean())}
                        for lv in DRIFT_LAMBDAS:
                            r[f"FalseAlarm_drift_{lv}@FPR5"] = float((sd[lv][name] > det.thr[name][0.05]).mean())
                        rows.append(r)
        print("seed", s, "done", flush=True)
    return pd.DataFrame(rows)


def per_sample_table(clean, att, splits, out):
    b = clean[clean.sample_id.isin(splits["benign"])]
    rows = [{"group": "benign (all)", "n": len(b), "mean_maxp": b.maxp.mean(), f"frac_maxp<{TAU}": (b.maxp < TAU).mean()}]
    for (a, ok), g in att.groupby(["attack", "success"]):
        rows.append({"group": f"{a} / {'success' if ok else 'failed'}", "n": len(g), "mean_maxp": g.maxp.mean(),
                     f"frac_maxp<{TAU}": (g.maxp < TAU).mean()})
    t = pd.DataFrame(rows).round(3)
    t.to_csv(f"{out}/E7_per_sample_confidence.csv", index=False)
    return t


def figure(df, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = {"L0_MAJ": ("Majority ratio (L0)", "C4", "--"), "L0_JS": ("JS (L0)", "C3", "--"),
            "L0_COMBINED": ("Combined labels (L0)", "C1", "--"),
            "L3_MEANCONF": ("Mean confidence (L3)", "C2", "-"), "L3_COMBINED": ("Labels + confidence (L3)", "C0", "-")}
    sub = df[df.n == 200]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.4))
    for axx, a in zip(axes, ATTACKS):
        for det, (lab, col, ls) in show.items():
            m = sub[(sub.attack == a) & (sub.detector == det)].groupby("alpha")["AUROC_vs_normal+mild"].agg(["mean", "std"])
            axx.errorbar(m.index, m["mean"], yerr=m["std"], color=col, ls=ls, marker="o", ms=3, capsize=2, label=lab)
        axx.axhline(.5, c="k", lw=.6, ls=":"); axx.set_xscale("log"); axx.set_ylim(0, 1.01); axx.grid(alpha=.3)
        axx.set_title(a); axx.set_xlabel("attack fraction α")
    axes[0].set_ylabel("AUROC (vs normal + mild drift)")
    axes[-1].legend(fontsize=7, loc="lower right")
    fig.suptitle("Fig. 6  Label-only (L0, dashed) vs labels + confidence (L3, solid), window n = 200", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{out}/Fig6_E7_confidence.png", dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="qwen2.5-3b")
    a = ap.parse_args()
    clean, att, splits = load(a.logs, a.model)
    seeds = sorted(int(s) for s in splits["pools"])
    print(per_sample_table(clean, att, splits, a.out).to_string(index=False))
    df = run(clean, att, splits, seeds)
    df.to_csv(f"{a.out}/E7_detection_all.csv", index=False)
    t = df[df.n == 200].groupby(["attack", "alpha", "detector"])[
        ["AUROC_vs_normal", "AUROC_vs_normal+mild", "Recall@FPR5", "FalseAlarm_drift_mild@FPR5",
         "FalseAlarm_drift_moderate@FPR5"]].agg(["mean", "std"]).round(3)
    t.to_csv(f"{a.out}/Table_E7_n200.csv")
    figure(df, a.out)
    print("done")


if __name__ == "__main__":
    main()
