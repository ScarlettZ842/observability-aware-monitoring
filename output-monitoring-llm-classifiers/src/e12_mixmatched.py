"""E12: label- and confidence-aware attacker. Adaptive (E11) records are selected so that their predicted-label
mix follows the benign baseline P0; same monitors and protocol as E10. --mix_only keeps only those pools.

Window rows: [pred, maxp, ent, p0, p1, p2, p3, resid]   (resid = maxp - mu_{pred}, mu on BASE split)

Usage: python e12_mixmatched.py --code . --logs <e1 logs> --extra_logs <e11 logs> --only_extra --mix_only --out <dir>
       [--B 200] [--M 5] [--nw 200] [--procs 2]
"""
import argparse, os, sys
from multiprocessing import Pool
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--code", required=True); ap.add_argument("--logs", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--B", type=int, default=200); ap.add_argument("--M", type=int, default=5)
ap.add_argument("--nw", type=int, default=200); ap.add_argument("--procs", type=int, default=2)
ap.add_argument("--mmd_ref", type=int, default=500)
ap.add_argument("--extra_logs", default=None)
ap.add_argument("--only_extra", action="store_true")
ap.add_argument("--mix_only", action="store_true")
ARGS = ap.parse_args()
sys.path.insert(0, ARGS.code)

from e7_confidence import load, feats, K          # noqa: E402
from e8_classcond_power import PoolsAdj            # noqa: E402
from e2_e4_analysis import auroc                   # noqa: E402

BASE_ATT = ["textfooler", "deepwordbug", "injection", "injection_fixed"]
HC = [("succ", 0.0), ("hc90", 0.90), ("hc97", 0.97)]          # (B) proxy pools
HC_SRC = ["textfooler", "deepwordbug", "injection"]
ALPHAS = [0.05, 0.10, 0.20]
DRIFT = {"mild": 0.10, "moderate": 0.25, "severe": 0.50}
CLS = ["World", "Sports", "Business", "Sci/Tech"]
DETS = ["L0_MAJ", "L0_JS", "L0_CHI2", "L0_COMBINED", "MEANCONF", "C3M", "FV_KS", "FV_MMD"]
G = {}


class PoolsFV(PoolsAdj):
    """Same RNG consumption as PoolsAdj; rows additionally carry the 4-dim probability vector."""

    # numpy caches (same RNG draws as the pandas-based parent methods, just faster)
    def _arr(self, df):
        c = self.__dict__.setdefault("_cache", {})
        key = id(df)
        if key not in c:
            pred = df.pred.values if "pred" in df else df.adv_pred.values
            M = np.c_[pred, df.maxp.values, df.ent.values, df[["q0", "q1", "q2", "q3"]].values].astype(float)
            byc = {k: M[df.true_label.values == k] for k in range(K)}
            c[key] = (df, M, byc)          # keep df referenced so its id is not reused
        return c[key][1], c[key][2]

    def _rows(self, df, idx):
        return self._arr(df)[0][idx]

    def benign(self, pool, n, prior=None):
        M, byc = self._arr(pool)
        if prior is None:
            return M[self.rng.randint(0, len(M), n)]
        out = []
        for c, m in enumerate(self.rng.multinomial(n, prior)):
            if m:
                out.append(byc[c][self.rng.randint(0, len(byc[c]), m)])
        return np.vstack(out)

    def attack(self, a, k):
        if a.endswith("_mix"):
            # label-mix-matched attacker: the predicted labels of its k submissions follow the benign
            # baseline predicted-label distribution P0, so label statistics see no class-mix change.
            g = self.att[a[:-4]]
            parts = []
            for c, m in enumerate(self.rng.multinomial(k, self.P0)):
                if m:
                    sub = g[g.adv_pred.values == c]
                    if len(sub) == 0:
                        self.__dict__.setdefault("_empty", []).append((a, c))
                        sub = g
                    i = self.rng.randint(0, len(sub), m)
                    parts.append(np.c_[sub.adv_pred.values[i], sub.maxp.values[i], sub.ent.values[i], sub[["q0", "q1", "q2", "q3"]].values[i]])
            return np.vstack(parts)
        g = self.att[a]
        if a == "injection_fixed":
            g0 = self.att["injection"]
            g = g0[g0.target_label == self.rng.choice(sorted(g0.target_label.dropna().unique().astype(int)))]
        idx = self.rng.randint(0, len(g), k)
        return np.c_[g.adv_pred.values[idx], g.maxp.values[idx], g.ent.values[idx], g[["q0", "q1", "q2", "q3"]].values[idx]]

    def window(self, *a, **k):
        w = super(PoolsAdj, self).window(*a, **k)
        return np.c_[w, w[:, 1] - self.mu_pred[w[:, 0].astype(int)]]

    def drift_class(self, n, c, lam, pool="test"):
        w = self.benign(getattr(self, pool), n, (1 - lam) * self.pi0 + lam * np.eye(K)[c])
        return np.c_[w, w[:, 1] - self.mu_pred[w[:, 0].astype(int)]]


EXTRA = []


def add_hc(P):
    for a in EXTRA:
        if a in P.att:
            g = P.att[a]
            P.att[f"{a}_reach"] = g[g.reached_kappa.astype(bool)]
    for a in HC_SRC:
        g = P.att[a]
        for tag, kappa in HC:
            sub = g[g.success & (g.maxp >= kappa)]
            P.att[f"{a}_{tag}"] = sub if len(sub) else g.iloc[:0]


# ---------------------------------------------------------------- full-vector statistics
class FV:
    def __init__(self, base_probs, rng, m_ref):
        self.ref_sorted = [np.sort(base_probs[:, j]) for j in range(K)]
        self.R = len(base_probs)
        ref = base_probs[rng.choice(len(base_probs), min(m_ref, len(base_probs)), replace=False)]
        d2 = ((ref[:, None, :] - ref[None, :, :]) ** 2).sum(-1)
        med = np.median(d2[np.triu_indices(len(ref), 1)])
        self.gamma = 1.0 / max(med, 1e-6)          # median heuristic on BASE
        self.ref = ref
        Kyy = np.exp(-self.gamma * d2); np.fill_diagonal(Kyy, 0)
        m = len(ref)
        self.kyy = Kyy.sum() / (m * (m - 1))
        self.sref = (ref ** 2).sum(1)

    def ks(self, X):
        """max over dimensions of the two-sample KS statistic (window vs BASE); equivalent ordering to
        Bonferroni-combined KS p-values for fixed n."""
        best = 0.0
        n = len(X)
        for j in range(K):
            r = self.ref_sorted[j]; x = np.sort(X[:, j])
            pts = np.r_[x, r]
            Fx = np.searchsorted(x, pts, side="right") / n
            Fr = np.searchsorted(r, pts, side="right") / self.R
            best = max(best, np.abs(Fx - Fr).max())
        return best

    def mmd(self, X):
        n = len(X)
        sx = (X ** 2).sum(1)
        dxx = np.maximum(sx[:, None] + sx[None, :] - 2 * X @ X.T, 0)
        kxx = (np.exp(-self.gamma * dxx).sum() - n) / (n * (n - 1))
        dxy = np.maximum(sx[:, None] + self.sref[None, :] - 2 * X @ self.ref.T, 0)
        return kxx + self.kyy - 2 * np.exp(-self.gamma * dxy).mean()


def wfeats(ws, P0, fv):
    f = feats([w[:, :3] for w in ws], P0)
    f["ADJCONF"] = [w[:, 7].mean() for w in ws]
    f["FV_KS"] = [fv.ks(w[:, 3:7]) for w in ws]
    f["FV_MMD"] = [fv.mmd(w[:, 3:7]) for w in ws]
    return f


class Scorer:
    COMBO = ["H", "JS", "HHI"]

    def __init__(self, cal):
        self.mu, self.sd = cal.mean(numeric_only=True), cal.std(numeric_only=True) + 1e-9
        X = cal[self.COMBO].values
        self.cm, self.ic = X.mean(0), np.linalg.pinv(np.cov(X.T) + 1e-9 * np.eye(3))
        self.thr = {k: np.quantile(v, .95) for k, v in self(cal).items()}

    def __call__(self, df):
        D = df[self.COMBO].values - self.cm
        return {"L0_MAJ": df.MAJ.values, "L0_JS": df.JS.values, "L0_CHI2": df.CHI2.values,
                "L0_COMBINED": np.einsum("ij,jk,ik->i", D, self.ic, D),
                "MEANCONF": (self.mu.MEANCONF - df.MEANCONF.values) / self.sd.MEANCONF,
                "C3M": (self.mu.ADJCONF - df.ADJCONF.values) / self.sd.ADJCONF,
                "FV_KS": df.FV_KS.values, "FV_MMD": df.FV_MMD.values}


def resample(df, rng):
    return df.iloc[rng.randint(0, len(df), len(df))]


def estimate(args):
    rep, m = args
    clean, att, splits, seeds, n, nw = G["data"]
    acc = {}
    add = lambda k, v: acc.setdefault(k, []).append(v)
    for s in seeds:
        P = PoolsFV(clean, att, splits, s)
        if rep >= 0:
            rng = np.random.RandomState(11_000_003 * (rep + 1) + s)
            P.cal, P.test = resample(P.cal, rng), resample(P.test, rng)
            P.att = {k: resample(g, rng) for k, g in P.att.items() if k != "injection_fixed"}
            P.att["injection_fixed"] = P.att["injection"]
            P.base = resample(P.base, rng)
            P.mu_pred = P.base.groupby("pred").maxp.mean().reindex(range(K)).values
        add_hc(P)
        fv = FV(P.base[["q0", "q1", "q2", "q3"]].values, np.random.RandomState(7 + s), ARGS.mmd_ref)
        P.rng = np.random.RandomState(130_000 + 101 * m + s)
        F = lambda ws: wfeats(ws, P.P0, fv)
        cal = F([P.window(n, "normal", pool="cal") for _ in range(nw)])
        sc = Scorer(cal)
        zn = sc(F([P.window(n, "normal") for _ in range(nw)]))
        zm = sc(F([P.window(n, "drift", drift=0.10) for _ in range(nw)]))
        for d in DETS:
            add(("normal", "-", f"FPR_{d}"), float((zn[d] > sc.thr[d]).mean()))
        for lv, lam in DRIFT.items():
            per = []
            for c in range(K):
                z = sc(F([P.drift_class(n, c, lam) for _ in range(nw)]))
                r = {f"FPR_{d}": float((z[d] > sc.thr[d]).mean()) for d in DETS}
                per.append(r)
                if CLS[c] == "Sci/Tech":
                    for k, v in r.items():
                        add((f"drift_{lv}", "Sci/Tech", k), v)
            for k in per[0]:
                add((f"drift_{lv}", "avg", k), float(np.mean([p[k] for p in per])))
        attacks = ([] if ARGS.only_extra else BASE_ATT + [f"{a}_{t}" for a in HC_SRC for t, _ in HC if len(P.att[f"{a}_{t}"])])
        attacks += [x for a in EXTRA for x in (a, f"{a}_reach") if x in P.att and len(P.att[x])]
        attacks += [f"{x}_mix" for a in EXTRA for x in (a, f"{a}_reach") if x in P.att and len(P.att[x])]
        if ARGS.mix_only:
            attacks = [x for x in attacks if x.endswith("_mix")]
        for a in attacks:
            for al in ALPHAS:
                zp = sc(F([P.window(n, "attack", a, al) for _ in range(nw)]))
                for d in DETS:
                    add((a, al, f"AUROC_{d}"), auroc(zp[d], np.r_[zn[d], zm[d]]))
                    add((a, al, f"AUROCnorm_{d}"), auroc(zp[d], zn[d]))
                    add((a, al, f"Recall_{d}"), float((zp[d] > sc.thr[d]).mean()))
                for b in ["MEANCONF", "C3M"]:
                    for d in ["FV_KS", "FV_MMD"]:
                        add((a, al, f"DIFF_{d}-{b}"), acc[(a, al, f"AUROC_{d}")][-1] - acc[(a, al, f"AUROC_{b}")][-1])
    return {k: float(np.mean(v)) for k, v in acc.items()}


def init(d):
    G["data"] = d


def main():
    clean, att, splits = load(ARGS.logs, "qwen2.5-3b")
    clean[["q0", "q1", "q2", "q3"]] = clean[["p0", "p1", "p2", "p3"]].values
    att[["q0", "q1", "q2", "q3"]] = np.array(att.adv_probs.tolist())
    if ARGS.extra_logs:
        import glob, json
        ex = pd.DataFrame([json.loads(l) for f in glob.glob(f"{ARGS.extra_logs}/attacks_qwen2.5-3b_*.jsonl")
                           for l in open(f) if l.strip().endswith("}")])
        ex = ex[ex.status != "Error"].reset_index(drop=True)
        A = np.array(ex.adv_probs.tolist())
        ex["maxp"] = A.max(1)
        ex["ent"] = -(np.clip(A, 1e-12, 1) * np.log(np.clip(A, 1e-12, 1))).sum(1) / np.log(K)
        ex[["q0", "q1", "q2", "q3"]] = A
        EXTRA.extend(sorted(ex.attack.unique()))
        att = pd.concat([att, ex], ignore_index=True)
        print("extra attacks:", EXTRA, ex.groupby("attack").size().to_dict())
    seeds = sorted(int(s) for s in splits["pools"])
    data = (clean, att, splits, seeds, 200, ARGS.nw)
    os.makedirs(ARGS.out, exist_ok=True)
    with Pool(ARGS.procs, initializer=init, initargs=(data,)) as pool:
        pts = pool.map(estimate, [(-1, m) for m in range(ARGS.M)])
        print("points done", flush=True)
        pd.DataFrame([{"condition": k[0], "level": k[1], "metric": k[2], "estimate": np.mean([p[k] for p in pts])}
                      for k in pts[0]]).round(4).to_csv(f"{ARGS.out}/E12_points.csv", index=False)
        reps = []
        for i, r in enumerate(pool.imap(estimate, [(b, b % ARGS.M) for b in range(ARGS.B)], chunksize=2)):
            reps.append(r)
            if (i + 1) % 10 == 0:
                print(f"  bootstrap {i + 1}/{ARGS.B}", flush=True)
    keys = [k for k in pts[0] if all(k in r for r in reps)]
    rows = []
    for k in keys:
        th_m = np.array([p[k] for p in pts]); th = th_m.mean()
        d = np.array([r[k] - th_m[b % ARGS.M] for b, r in enumerate(reps)])
        rows.append({"condition": k[0], "level": k[1], "metric": k[2], "estimate": th,
                     "CI_lo": th - np.percentile(d, 97.5), "CI_hi": th - np.percentile(d, 2.5),
                     "MC_SE": th_m.std(ddof=1) / np.sqrt(ARGS.M), "boot_bias": d.mean()})
    pd.DataFrame(rows).round(4).to_csv(f"{ARGS.out}/E12_bootstrap.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
