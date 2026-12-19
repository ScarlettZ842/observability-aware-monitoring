"""E2-E4 analysis on the E1 logs (CPU only).

Usage:  python e2_e4_analysis.py --logs <e1_logs dir> --out <results dir> [--model qwen2.5-3b] [--model2 llama3.2-3b]

Window = n consecutive classifier outputs. Only predicted labels are used (output-only monitoring).
Leakage control: the benign pool is split (per analysis seed) into BASE (estimate P0),
CAL (thresholds / detector fitting, benign only) and TEST (benign part of evaluation windows), by sample_id.
Attack windows of analysis seed s use only attack records generated on attack pool s.
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd
from scipy.stats import chi2 as chi2dist

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e0_metrics import js, hhi

K = 4
ATTACKS = ["textfooler", "deepwordbug", "injection"]
E2_ATTACKS = ATTACKS + ["injection_fixed"]   # E2 only: fixed-target campaign built from injection logs
FAMILY = {"textfooler": "Word", "deepwordbug": "Char", "injection": "Instruction"}
ALPHAS = [0.01, 0.05, 0.10, 0.20, 0.50]
NS = [50, 100, 200, 500]
DRIFT_LAMBDAS = {"mild": 0.10, "moderate": 0.25, "severe": 0.50}
N_WIN = 300          # windows per condition
EPS = 1e-12


# ------------------------------------------------------------------ loading
def load_logs(d, model):
    clean = pd.read_csv(f"{d}/clean_{model}.csv")
    rows = []
    for fp in glob.glob(f"{d}/attacks_{model}_*.jsonl"):
        for line in open(fp):
            line = line.strip()
            if line.endswith("}"):
                rows.append(json.loads(line))
    att = pd.DataFrame(rows)
    att = att[att.status != "Error"].reset_index(drop=True)
    splits = json.load(open(f"{d}/splits.json"))
    return clean, att, splits


# ------------------------------------------------------------------ features
def hist(preds):
    return np.bincount(np.asarray(preds, int), minlength=K) / max(len(preds), 1)


def features(P, P0):
    Pn = np.clip(P, 0, None)
    nz = Pn[Pn > 0]
    H = float(-(nz * np.log(nz)).sum() / np.log(K))
    return {"H": H, "JS": js(P, P0), "HHI": hhi(P), "MAJ": float(P.max())}


def chi2_score(counts, P0):
    n = counts.sum()
    exp = np.clip(P0 * n, EPS, None)
    return float(((counts - exp) ** 2 / exp).sum())


# ------------------------------------------------------------------ pools
class Pools:
    def __init__(self, clean, att, splits, seed):
        rng = np.random.RandomState(100 + seed)
        benign = np.array(splits["benign"])
        benign = benign[np.isin(benign, clean.sample_id.values)]
        rng.shuffle(benign)
        a, b = int(.4 * len(benign)), int(.7 * len(benign))
        cp = clean.set_index("sample_id")
        self.base = cp.loc[benign[:a]]
        self.cal = cp.loc[benign[a:b]]
        self.test = cp.loc[benign[b:]]
        self.P0 = hist(self.base.pred.values)
        self.pi0 = np.bincount(self.base.true_label.values, minlength=K) / len(self.base)
        self.att = {k: g for k, g in att[att.seed == seed].groupby("attack")}
        if "injection" in self.att and "target_label" in self.att["injection"]:
            self.att["injection_fixed"] = self.att["injection"]
        self.rng = rng

    def benign_preds(self, pool, n, prior=None):
        if prior is None:
            return pool.pred.values[self.rng.randint(0, len(pool), n)]
        counts = self.rng.multinomial(n, prior)
        out = []
        for c, m in enumerate(counts):
            sub = pool.pred.values[pool.true_label.values == c]
            if m:
                out.append(sub[self.rng.randint(0, len(sub), m)])
        return np.concatenate(out) if out else np.array([], int)

    def attack_preds(self, attack, k, match_rate=None, match_prior=False):
        if attack == "injection_fixed":
            # one campaign target per window: attacker always pushes towards the same class
            g0 = self.att["injection"]
            c = self.rng.choice(sorted(g0.target_label.dropna().unique().astype(int)))
            g = g0[g0.target_label == c]
            return g.adv_pred.values[self.rng.randint(0, len(g), k)]
        g = self.att[attack]
        if match_rate is None and not match_prior:
            return g.adv_pred.values[self.rng.randint(0, len(g), k)]
        # confounder control: fixed success rate and/or class composition
        if match_prior:
            labs = self.rng.choice(K, size=k, p=self.pi0)
        else:
            labs = g.true_label.values[self.rng.randint(0, len(g), k)]
        out = []
        for lab in labs:
            sub = g[g.true_label == lab]
            if match_rate is not None:
                want = self.rng.rand() < match_rate
                sub2 = sub[sub.success == want]
                sub = sub2 if len(sub2) else sub
            if not len(sub):
                sub = g
            out.append(sub.adv_pred.values[self.rng.randint(0, len(sub))])
        return np.array(out)

    def window(self, n, kind, attack=None, alpha=0.0, drift=None, pool="test", **kw):
        pool = getattr(self, pool)
        if kind == "normal":
            p = self.benign_preds(pool, n)
        elif kind == "drift":
            c = self.rng.randint(K)
            prior = (1 - drift) * self.pi0 + drift * np.eye(K)[c]
            p = self.benign_preds(pool, n, prior)
        else:
            k = max(1, int(round(alpha * n)))
            p = np.concatenate([self.benign_preds(pool, n - k), self.attack_preds(attack, k, **kw)])
        return p


def feats_from_counts(C, P0):
    """Vectorised features for many windows. C: (m, K) label counts."""
    C = np.asarray(C, float)
    n = C.sum(1, keepdims=True)
    P = C / n
    with np.errstate(divide="ignore", invalid="ignore"):
        H = -np.nansum(np.where(P > 0, P * np.log(P), 0), 1) / np.log(K)
        M = 0.5 * (P + P0)
        kl = lambda A, B: np.nansum(np.where(A > 0, A * np.log2(A / B), 0), 1)
        JSv = 0.5 * kl(P, M) + 0.5 * kl(np.broadcast_to(P0, P.shape), M)
    HHI = ((P ** 2).sum(1) - 1 / K) / (1 - 1 / K)
    exp = np.clip(P0 * n, EPS, None)
    CHI = ((C - exp) ** 2 / exp).sum(1)
    d = {"H": H, "JS": JSv, "HHI": HHI, "MAJ": P.max(1), "CHI2": CHI}
    d.update({f"P{j}": P[:, j] for j in range(K)})
    d.update({f"dP{j}": P[:, j] - P0[j] for j in range(K)})
    return pd.DataFrame(d)


def window_feats(preds, P0):
    return feats_from_counts(np.bincount(np.asarray(preds, int), minlength=K)[None], P0).iloc[0].to_dict()


def batch_feats(P, m, P0, *args, **kw):
    """m windows from Pools.window(*args, **kw) -> feature DataFrame."""
    C = np.stack([np.bincount(P.window(*args, **kw), minlength=K) for _ in range(m)])
    return feats_from_counts(C, P0)


# ------------------------------------------------------------------ E2 detection
SINGLE = {"MAJ": "Majority-class ratio", "H": "Prediction entropy", "JS": "JS divergence",
          "CHI2": "Chi-square (BBSD-style)"}
COMBO = ["H", "JS", "HHI"]


class Detectors:
    """Fit on benign CAL windows only."""

    def __init__(self, cal_df):
        self.med = {c: cal_df[c].median() for c in ["MAJ", "H"]}
        self.mad = {c: (cal_df[c] - self.med[c]).abs().median() + 1e-9 for c in ["MAJ", "H"]}
        X = cal_df[COMBO].values
        self.mu = X.mean(0)
        self.icov = np.linalg.pinv(np.cov(X.T) + 1e-9 * np.eye(len(COMBO)))
        self.thr = {}
        sc = self.scores(cal_df)
        for name in sc:
            self.thr[name] = {f: np.quantile(sc[name], 1 - f) for f in (0.01, 0.05)}

    def scores(self, df):
        out = {
            "MAJ": df["MAJ"].values,                                   # one-sided: concentration
            "H": np.abs(df["H"].values - self.med["H"]) / self.mad["H"],  # two-sided deviation
            "JS": df["JS"].values,
            "CHI2": df["CHI2"].values,
        }
        D = df[COMBO].values - self.mu
        out["COMBINED"] = np.einsum("ij,jk,ik->i", D, self.icov, D)
        return out


def auroc(pos, neg):
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return roc_auc_score(y, np.r_[pos, neg])


def auprc(pos, neg):
    from sklearn.metrics import average_precision_score
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return average_precision_score(y, np.r_[pos, neg])


def run_e2(clean, att, splits, seeds, out):
    rows, delay_rows = [], []
    for s in seeds:
        P = Pools(clean, att, splits, s)
        for n in NS:
            cal = batch_feats(P, N_WIN, P.P0, n, "normal", pool="cal")
            det = Detectors(cal)
            normal = batch_feats(P, N_WIN, P.P0, n, "normal")
            drift = {lv: batch_feats(P, N_WIN, P.P0, n, "drift", drift=l) for lv, l in DRIFT_LAMBDAS.items()}
            neg_all = pd.concat([normal] + list(drift.values()))
            sn, sneg = det.scores(normal), det.scores(neg_all)
            sdrift = {lv: det.scores(d) for lv, d in drift.items()}
            for a in E2_ATTACKS:
                if a not in P.att:
                    continue
                for al in ALPHAS:
                    pos = batch_feats(P, N_WIN, P.P0, n, "attack", a, al)
                    sp = det.scores(pos)
                    for name in sp:
                        r = {"seed": s, "n": n, "attack": a, "alpha": al, "detector": name,
                             "AUROC_vs_normal": auroc(sp[name], sn[name]),
                             "AUROC_vs_normal+drift": auroc(sp[name], sneg[name]),
                             "AUPRC_vs_normal+drift": auprc(sp[name], sneg[name]),
                             "AUROC_vs_normal+mild": auroc(sp[name], np.r_[sn[name], sdrift["mild"][name]])}
                        for f in (0.01, 0.05):
                            t = det.thr[name][f]
                            r[f"Recall@FPR{int(f*100)}"] = float((sp[name] > t).mean())
                            for lv in DRIFT_LAMBDAS:
                                r[f"FalseAlarm_drift_{lv}@FPR{int(f*100)}"] = float((sdrift[lv][name] > t).mean())
                        rows.append(r)
            # detection delay (streaming), n = this window size, step 10
            if n in (100, 200):
                for name in ["JS", "CHI2", "COMBINED", "MAJ"]:   # control: no attack at all
                    hits = 0
                    for _ in range(50):
                        stream = P.benign_preds(P.test, 3000)
                        cum = np.vstack([np.zeros(K), np.cumsum(np.eye(K)[stream], 0)])
                        ts = np.arange(n, 3001, 10)
                        sc = det.scores(feats_from_counts(cum[ts] - cum[ts - n], P.P0))[name]
                        hits += bool((sc[ts > 1000] > det.thr[name][0.01]).any())
                    delay_rows.append({"seed": s, "n": n, "attack": "NONE(control)", "alpha": 0.0, "detector": name,
                                       "median_delay_requests": np.nan, "detected_within_2000": hits / 50,
                                       "pre_attack_false_alarms_per_stream": np.nan})
                for a in E2_ATTACKS:
                    if a not in P.att:
                        continue
                    for al in (0.05, 0.10, 0.20):
                        for name in ["JS", "CHI2", "COMBINED", "MAJ"]:
                            delays, pre_alarms = [], 0
                            for _ in range(50):
                                pre, post = 1000, 2000
                                benign = P.benign_preds(P.test, pre + post)
                                is_att = np.r_[np.zeros(pre, bool), P.rng.rand(post) < al]
                                stream = benign.copy()
                                ap = P.attack_preds(a, int(is_att.sum()))
                                stream[is_att] = ap
                                cum = np.vstack([np.zeros(K), np.cumsum(np.eye(K)[stream], 0)])
                                ts = np.arange(n, pre + post + 1, 10)
                                sc = det.scores(feats_from_counts(cum[ts] - cum[ts - n], P.P0))[name]
                                alarm = sc > det.thr[name][0.01]
                                pre_alarms += int(alarm[ts <= pre].sum())
                                post_hits = ts[(ts > pre) & alarm]
                                delays.append(np.nan if not len(post_hits) else post_hits[0] - pre)
                            delay_rows.append({"seed": s, "n": n, "attack": a, "alpha": al, "detector": name,
                                               "median_delay_requests": np.nanmedian(delays) if np.isfinite(delays).any() else np.nan,
                                               "detected_within_2000": float(np.isfinite(delays).mean()),
                                               "pre_attack_false_alarms_per_stream": pre_alarms / 50})
    e2 = pd.DataFrame(rows)
    e2.to_csv(f"{out}/E2_detection_all.csv", index=False)
    pd.DataFrame(delay_rows).to_csv(f"{out}/E2_delay.csv", index=False)
    return e2, pd.DataFrame(delay_rows)


# ------------------------------------------------------------------ E1 descriptive
def run_e1(clean, att, splits, seeds, out):
    rows = []
    for s in seeds:
        P = Pools(clean, att, splits, s)
        for a, g in P.att.items():
            if a == "injection_fixed":
                continue
            Pa = hist(g.adv_pred.values)
            f = features(Pa, P.P0)
            r = {"seed": s, "attack": a, "n_attacked": len(g), "ASR": g.success.mean(),
                 "mean_queries": g.n_queries.mean(), **f, **{f"P{j}": Pa[j] for j in range(K)}}
            if "off_label" in g:
                r["off_label_rate"] = g.off_label.mean()
            rows.append(r)
        r = {"seed": s, "attack": "clean(benign pool)", "n_attacked": len(P.test), "ASR": np.nan,
             **features(hist(P.test.pred.values), P.P0), **{f"P{j}": hist(P.test.pred.values)[j] for j in range(K)}}
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(f"{out}/E1_fingerprints_per_seed.csv", index=False)
    agg = df.groupby("attack").agg(["mean", "std"]).round(4)
    agg.to_csv(f"{out}/E1_fingerprints_mean_std.csv")
    return df


# ------------------------------------------------------------------ E3 attribution
FEAT3 = ["H", "JS", "HHI", "MAJ"] + [f"P{j}" for j in range(K)] + [f"dP{j}" for j in range(K)]


def make_e3_windows(P, n, alpha, matched, n_win, attacks=ATTACKS, rate=None):
    X, y = [], []
    for _ in range(n_win):
        X.append(window_feats(P.window(n, "normal"), P.P0)); y.append("Benign")
    for a in attacks:
        if a not in P.att:
            continue
        kw = dict(match_rate=rate, match_prior=True) if matched else {}
        for _ in range(n_win):
            X.append(window_feats(P.window(n, "attack", a, alpha, **kw), P.P0)); y.append(FAMILY[a])
    return pd.DataFrame(X), np.array(y)


def run_e3(clean, att, splits, seeds, out, n=200, alpha=0.2, tau=0.5):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import f1_score, balanced_accuracy_score, confusion_matrix

    common_rate = att.groupby("attack").success.mean().min()  # match all families to the lowest ASR
    rows, cms = [], {}
    for matched in (False, True):
        data = {}
        for s in seeds:
            P = Pools(clean, att, splits, s)
            data[s] = make_e3_windows(P, n, alpha, matched, 200, rate=common_rate)
        for clf_name, mk in [("LogReg", lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
                             ("RandomForest", lambda: RandomForestClassifier(300, random_state=0))]:
            yt_all, yp_all, cover = [], [], []
            for test_s in seeds:  # leave-one-seed-out (seed = disjoint attack pool)
                Xtr = pd.concat([data[s][0] for s in seeds if s != test_s])
                ytr = np.concatenate([data[s][1] for s in seeds if s != test_s])
                Xte, yte = data[test_s]
                m = mk().fit(Xtr[FEAT3].values, ytr)
                pr = m.predict_proba(Xte[FEAT3].values)
                yp = m.classes_[pr.argmax(1)]
                yt_all.append(yte); yp_all.append(yp); cover.append(pr.max(1) >= tau)
            yt, yp, cv = np.concatenate(yt_all), np.concatenate(yp_all), np.concatenate(cover)
            labels = ["Benign", "Word", "Char", "Instruction"]
            rows.append({"matched_confounders": matched, "classifier": clf_name,
                         "MacroF1": f1_score(yt, yp, average="macro"),
                         "BalancedAcc": balanced_accuracy_score(yt, yp),
                         f"coverage(maxprob>={tau})": cv.mean(),
                         "MacroF1_on_covered": f1_score(yt[cv], yp[cv], average="macro") if cv.any() else np.nan})
            cms[(matched, clf_name)] = pd.DataFrame(confusion_matrix(yt, yp, labels=labels), index=labels, columns=labels)
    res = pd.DataFrame(rows)
    res.to_csv(f"{out}/E3_attribution.csv", index=False)
    for (mt, cn), cm in cms.items():
        cm.to_csv(f"{out}/E3_cm_{'matched' if mt else 'unmatched'}_{cn}.csv")
    return res, cms, common_rate


# ------------------------------------------------------------------ E4
def run_e4_lofo(clean, att, splits, seeds, out, n=200, alpha=0.2, tau=0.5):
    """Leave-one-attack-family-out: does stage 1 still fire, does stage 2 say Unknown?"""
    from sklearn.ensemble import RandomForestClassifier
    rows = []
    present = [a for a in ATTACKS if a in set(att.attack)]
    for held in present:
        known = [a for a in present if a != held]
        for test_s in seeds:
            Xtr, ytr = [], []
            for s in seeds:
                if s == test_s:
                    continue
                P = Pools(clean, att, splits, s)
                X, y = make_e3_windows(P, n, alpha, False, 200, attacks=known)
                Xtr.append(X); ytr.append(y)
            m = RandomForestClassifier(300, random_state=0).fit(pd.concat(Xtr)[FEAT3].values, np.concatenate(ytr))
            P = Pools(clean, att, splits, test_s)
            cal = pd.DataFrame([window_feats(P.window(n, "normal", pool="cal"), P.P0) for _ in range(N_WIN)])
            det = Detectors(cal)
            Xh = pd.DataFrame([window_feats(P.window(n, "attack", held, alpha), P.P0) for _ in range(200)])
            fired = det.scores(Xh)["COMBINED"] > det.thr["COMBINED"][0.05]
            pr = m.predict_proba(Xh[FEAT3].values)
            unknown = pr.max(1) < tau
            pred = m.classes_[pr.argmax(1)]
            rows.append({"held_out": held, "seed": test_s, "stage1_detect_rate@FPR5": fired.mean(),
                         "stage2_unknown_rate": unknown.mean(),
                         "stage2_called_benign": (pred[~unknown] == "Benign").mean() if (~unknown).any() else np.nan,
                         "stage2_misattributed_known": ((pred != "Benign") & ~unknown).mean()})
    df = pd.DataFrame(rows)
    df.to_csv(f"{out}/E4_leave_one_family_out.csv", index=False)
    return df


def run_e4_transfer(d, model, model2, splits, seeds, out, n=200):
    """Detector calibrated on model A, applied to model B (and recalibrated on B)."""
    fp = f"{d}/transfer_{model2}.jsonl"
    if not (os.path.exists(fp) and os.path.exists(f"{d}/clean_{model2}.csv")):
        print("E4 transfer: logs for model 2 not found, skipping")
        return None
    cleanA, attA, _ = load_logs(d, model)
    cleanB = pd.read_csv(f"{d}/clean_{model2}.csv")
    tr = pd.DataFrame([json.loads(l) for l in open(fp) if l.strip().endswith("}")])
    tr["success"] = np.where(tr.attack == "injection", (tr.adv_pred == tr.target_label) & (tr.adv_pred != tr.true_label),
                             tr.adv_pred != tr.true_label)
    rows = []
    for s in seeds:
        PA = Pools(cleanA, attA, splits, s)
        PB = Pools(cleanB, tr, splits, s)
        calA = pd.DataFrame([window_feats(PA.window(n, "normal", pool="cal"), PA.P0) for _ in range(N_WIN)])
        calB = pd.DataFrame([window_feats(PB.window(n, "normal", pool="cal"), PB.P0) for _ in range(N_WIN)])
        detA, detB = Detectors(calA), Detectors(calB)
        normB_A = pd.DataFrame([window_feats(PB.window(n, "normal"), PA.P0) for _ in range(N_WIN)])
        normB_B = pd.DataFrame([window_feats(PB.window(n, "normal"), PB.P0) for _ in range(N_WIN)])
        for a in ATTACKS:
            if a not in PB.att:
                continue
            for al in (0.05, 0.1, 0.2):
                posA = pd.DataFrame([window_feats(PB.window(n, "attack", a, al), PA.P0) for _ in range(N_WIN)])
                posB = pd.DataFrame([window_feats(PB.window(n, "attack", a, al), PB.P0) for _ in range(N_WIN)])
                for name in ["JS", "CHI2", "COMBINED"]:
                    rows.append({"seed": s, "attack": a, "alpha": al, "detector": name,
                                 "transfer_ASR_on_B": PB.att[a].success.mean(),
                                 "AUROC_calibA": auroc(detA.scores(posA)[name], detA.scores(normB_A)[name]),
                                 "FPR_on_B_normal_with_thrA": float((detA.scores(normB_A)[name] > detA.thr[name][0.05]).mean()),
                                 "AUROC_recalibB": auroc(detB.scores(posB)[name], detB.scores(normB_B)[name])})
    df = pd.DataFrame(rows)
    df.to_csv(f"{out}/E4_cross_model.csv", index=False)
    return df


# ------------------------------------------------------------------ figures
def figures(e1, e2, e3cms, out, clean, splits, att, seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = ["World", "Sports", "Business", "Sci/Tech"]

    # Fig 1: clean vs attacked prediction distributions
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    g = e1.groupby("attack")[[f"P{j}" for j in range(K)]].mean()
    order = ["clean(benign pool)"] + [a for a in ATTACKS if a in g.index]
    w = 0.8 / len(order)
    for k, a in enumerate(order):
        ax.bar(np.arange(K) + k * w, g.loc[a].values, w, label=a)
    ax.set_xticks(np.arange(K) + 0.4 - w / 2); ax.set_xticklabels(labels)
    ax.set_ylabel("share of predictions"); ax.legend(fontsize=7); ax.set_title("Fig. 1  Predicted-label distribution")
    fig.tight_layout(); fig.savefig(f"{out}/Fig1_pred_distributions.png", dpi=200); plt.close(fig)

    # Fig 2: feature shifts per attack (mean ± std over seeds)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    for axx, f in zip(axes, ["H", "JS", "HHI"]):
        m = e1.groupby("attack")[f].agg(["mean", "std"]).reindex(order)
        axx.bar(range(len(order)), m["mean"], yerr=m["std"], capsize=3)
        axx.set_xticks(range(len(order))); axx.set_xticklabels(order, rotation=30, ha="right", fontsize=7); axx.set_title(f)
    fig.suptitle("Fig. 2  Output-distribution features (fully attacked set, mean ± sd over 3 seeds)", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{out}/Fig2_feature_shifts.png", dpi=200); plt.close(fig)

    # Fig 3: AUROC vs alpha (n=200), vs normal+drift
    sub = e2[e2.n == 200]
    atks = [a for a in E2_ATTACKS if a in set(sub.attack)]
    fig, axes = plt.subplots(1, len(atks), figsize=(4 * len(atks), 3.2), squeeze=False)
    for axx, a in zip(axes[0], atks):
        for k, (det, gg) in enumerate(sub[sub.attack == a].groupby("detector")):
            col = f"C{k}"
            m = gg.groupby("alpha")["AUROC_vs_normal"].agg(["mean", "std"])
            axx.errorbar(m.index, m["mean"], yerr=m["std"], marker="o", ms=3, capsize=2, color=col, label=det)
            m2 = gg.groupby("alpha")["AUROC_vs_normal+mild"].mean()
            axx.plot(m2.index, m2.values, ls="--", lw=1, color=col)
        axx.axhline(0.5, c="k", lw=.6, ls=":")
        axx.set_xscale("log"); axx.set_title(a); axx.set_xlabel("attack fraction α"); axx.set_ylim(0, 1.01); axx.grid(alpha=.3)
    axes[0][0].set_ylabel("AUROC  (solid: vs normal; dashed: vs normal + mild drift)", fontsize=7); axes[0][-1].legend(fontsize=7)
    fig.suptitle("Fig. 3  Detection, window n = 200", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{out}/Fig3_auroc_vs_alpha.png", dpi=200); plt.close(fig)

    # Fig 3b: false alarms under benign drift
    fa = e2[(e2.n == 200)].groupby("detector")[[f"FalseAlarm_drift_{lv}@FPR5" for lv in DRIFT_LAMBDAS]].mean()
    fa.columns = [f"{lv} (λ={l})" for lv, l in DRIFT_LAMBDAS.items()]
    ax = fa.plot.bar(figsize=(7, 3.2), rot=0); ax.set_ylabel("alarm rate on benign drift"); ax.axhline(0.05, ls="--", c="k", lw=.8)
    ax.legend(fontsize=7, title="class-prior drift", title_fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left")
    ax.set_title("Fig. 3b  False alarms under benign class-prior drift (threshold @ 5% FPR on normal)", fontsize=8)
    plt.tight_layout(); plt.savefig(f"{out}/Fig3b_drift_false_alarms.png", dpi=200); plt.close()

    # Heatmap (E4): AUROC over n x alpha for COMBINED, per attack
    fig, axes = plt.subplots(1, len(atks), figsize=(4 * len(atks), 3), squeeze=False)
    for axx, a in zip(axes[0], atks):
        hm = e2[(e2.attack == a) & (e2.detector == "COMBINED")].groupby(["n", "alpha"])["AUROC_vs_normal"].mean().unstack()
        im = axx.imshow(hm.values, vmin=.4, vmax=1, cmap="viridis", aspect="auto")
        axx.set_xticks(range(hm.shape[1])); axx.set_xticklabels(hm.columns); axx.set_yticks(range(hm.shape[0])); axx.set_yticklabels(hm.index)
        axx.set_xlabel("α"); axx.set_ylabel("n"); axx.set_title(a)
        for i in range(hm.shape[0]):
            for j in range(hm.shape[1]):
                axx.text(j, i, f"{hm.values[i, j]:.2f}", ha="center", va="center", fontsize=7, color="w" if hm.values[i, j] < .8 else "k")
    fig.colorbar(im, ax=axes[0].tolist(), shrink=.8)
    fig.suptitle("Fig. 5  COMBINED detector AUROC (vs normal traffic) by window size n and attack fraction α", fontsize=9, y=1.03)
    fig.savefig(f"{out}/Fig5_window_alpha_heatmap.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    # Fig 4: attribution confusion matrices
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
    for axx, mt in zip(axes, (False, True)):
        cm = e3cms[(mt, "RandomForest")]
        cmn = cm.values / cm.values.sum(1, keepdims=True)
        axx.imshow(cmn, vmin=0, vmax=1, cmap="Blues")
        axx.set_xticks(range(len(cm))); axx.set_xticklabels(cm.columns, rotation=30, fontsize=7)
        axx.set_yticks(range(len(cm))); axx.set_yticklabels(cm.index, fontsize=7)
        for i in range(len(cm)):
            for j in range(len(cm)):
                axx.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7)
        axx.set_title("confounders matched" if mt else "unmatched", fontsize=8)
    fig.suptitle("Fig. 4  Attack-family attribution (RF, leave-one-seed-out)", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{out}/Fig4_attribution_cm.png", dpi=200); plt.close(fig)


def summary_tables(e2, out):
    t = e2[e2.n == 200].groupby(["attack", "alpha", "detector"])[
        ["AUROC_vs_normal", "AUROC_vs_normal+drift", "AUPRC_vs_normal+drift", "Recall@FPR1", "Recall@FPR5",
         "FalseAlarm_drift_moderate@FPR5", "AUROC_vs_normal+mild"]].agg(["mean", "std"]).round(3)
    t.to_csv(f"{out}/Table2_detection_n200.csv")
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="qwen2.5-3b")
    ap.add_argument("--model2", default="llama3.2-3b")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    clean, att, splits = load_logs(a.logs, a.model)
    seeds = sorted(int(s) for s in splits["pools"])
    print("E1 ..."); e1 = run_e1(clean, att, splits, seeds, a.out)
    print("E2 ..."); e2, dl = run_e2(clean, att, splits, seeds, a.out)
    summary_tables(e2, a.out)
    print("E3 ..."); e3, cms, rate = run_e3(clean, att, splits, seeds, a.out)
    print(e3.round(3).to_string(index=False), "\n(common success rate used for matching:", round(rate, 3), ")")
    print("E4 ..."); lofo = run_e4_lofo(clean, att, splits, seeds, a.out)
    print(lofo.groupby("held_out").mean(numeric_only=True).round(3))
    tr = run_e4_transfer(a.logs, a.model, a.model2, splits, seeds, a.out)
    if tr is not None:
        print(tr.groupby(["attack", "detector"]).mean(numeric_only=True).round(3))
    figures(e1, e2, cms, a.out, clean, splits, att, seeds)
    print("done ->", a.out)


if __name__ == "__main__":
    main()
