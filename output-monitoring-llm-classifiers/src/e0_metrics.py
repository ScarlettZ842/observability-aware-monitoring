"""E0: corrected Attack Entropy + label-free output-distribution metrics.

Confusion-matrix convention: C[i, j] = #samples with TRUE class i predicted as j.

Label-REQUIRED (offline, retrospective):
  AE_i      per-class error-distribution entropy. q_i(j) = C[i,j] / sum_{k!=i} C[i,k], j != i
            AE_i = -sum_j q_i(j) log q_i(j) / log(K-1)          in [0,1]; 0 = all errors to one class
  AE_ind_i  same, on attack-INDUCED errors D = max(C_eps - C_0, 0) (off-diagonal), fixing the
            negative entries of the original "Attack Confusion Matrix"
  AE_glob   entropy of all off-diagonal errors / log(K(K-1))

Label-FREE (deployable; uses only the predicted-label marginal P(j) = sum_i C[i,j] / N):
  H_pred    -sum P log P / log K
  JS        Jensen-Shannon divergence (base 2, in [0,1]) between P_eps and the clean P_0
  HHI       normalised Herfindahl concentration (sum P^2 - 1/K) / (1 - 1/K)
  MAJ       majority-class ratio max_j P(j)
"""
import numpy as np


def _entropy(p, norm):
    p = np.asarray(p, float)
    s = p.sum()
    if s <= 0 or norm <= 0:
        return np.nan
    p = p[p > 0] / s
    return float(-(p * np.log(p)).sum() / norm)


def per_class_error_entropy(C):
    C = np.asarray(C, float)
    K = C.shape[0]
    out = np.full(K, np.nan)
    for i in range(K):
        row = np.delete(C[i], i)
        out[i] = _entropy(row, np.log(K - 1))
    return out


def induced_matrix(C_eps, C_0):
    D = np.clip(np.asarray(C_eps, float) - np.asarray(C_0, float), 0, None)
    np.fill_diagonal(D, 0)
    return D


def global_error_entropy(C):
    C = np.asarray(C, float).copy()
    K = C.shape[0]
    np.fill_diagonal(C, 0)
    return _entropy(C.ravel(), np.log(K * (K - 1)))


def pred_marginal(C):
    C = np.asarray(C, float)
    return C.sum(0) / C.sum()


def js(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    m = 0.5 * (p + q)

    def kl(a, b):
        mask = a > 0
        return float((a[mask] * np.log2(a[mask] / b[mask])).sum())

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def hhi(p):
    p = np.asarray(p, float)
    K = len(p)
    return float(((p ** 2).sum() - 1 / K) / (1 - 1 / K))


def label_free(p, p0):
    K = len(p)
    return {"H_pred": _entropy(p, np.log(K)), "JS": js(p, p0), "HHI": hhi(p), "MAJ": float(np.max(p))}


def analyse_series(cms, eps, accs=None):
    """cms: list of KxK confusion matrices, cms[0] must be the clean (eps=0) matrix."""
    import pandas as pd
    C0 = np.asarray(cms[0])
    P0 = pred_marginal(C0)
    rows, per_class = [], []
    for k, (C, e) in enumerate(zip(cms, eps)):
        C = np.asarray(C)
        acc = np.trace(C) / C.sum()
        lf = label_free(pred_marginal(C), P0)
        ae = per_class_error_entropy(C)
        ae_ind = per_class_error_entropy(induced_matrix(C, C0)) if k > 0 else np.full(C.shape[0], np.nan)
        rows.append({"eps": e, "acc": acc, "acc_logged": None if accs is None else accs[k],
                     "AE_mean": np.nanmean(ae), "AE_ind_mean": np.nanmean(ae_ind) if k > 0 else np.nan,
                     "AE_glob": global_error_entropy(C), **lf})
        for i in range(C.shape[0]):
            per_class.append({"eps": e, "cls": i, "AE": ae[i], "AE_ind": ae_ind[i]})
    return pd.DataFrame(rows), pd.DataFrame(per_class)


def plot_summary(results, out_png, title_suffix=""):
    """results: dict name -> summary DataFrame."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for name, df in results.items():
        axes[0].plot(df.eps, df.acc, marker="o", ms=3, label=name)
        axes[1].plot(df.eps, df.AE_ind_mean, marker="o", ms=3, label=f"{name}  (needs labels)")
        axes[2].plot(df.eps, df.JS, marker="o", ms=3, label=f"{name}  JS")
        axes[2].plot(df.eps, df.H_pred, ls="--", lw=1, label=f"{name}  H(pred)")
    axes[0].set_title("Accuracy")
    axes[1].set_title("Attack-induced error entropy (mean over classes)")
    axes[2].set_title("Label-free: JS(P_eps, P_0) and H(pred)")
    for a in axes:
        a.set_xlabel("FGSM epsilon")
        a.grid(alpha=.3)
        a.legend(fontsize=7)
    fig.suptitle(title_suffix, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
