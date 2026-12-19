"""Paper figures (vector PDF), generated from the result CSVs in ../results."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
                     "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.linewidth": 0.6, "lines.linewidth": 1.1,
                     "pdf.fonttype": 42})
W2 = 6.9  # full text width (inches) for figure*
CLS = ["World", "Sports", "Business", "Sci/Tech"]

# ---------------------------------------------------------------- Fig 1: sink-class effect (E0 + E1)
e0 = pd.read_csv(os.path.join(R, "E0_mnist_summary.csv"))
fig, ax = plt.subplots(1, 2, figsize=(W2, 1.85), gridspec_kw={"width_ratios": [1, 1.15]})
a = ax[0]
a.plot(e0.eps, e0.acc, "-o", ms=2.5, c="k", label="accuracy")
a.plot(e0.eps, e0.MAJ, "-s", ms=2.5, c="C3", label="share of most-predicted class (8)")
a.plot(e0.eps, e0.JS, "--", c="C0", label="JS$(P_\\epsilon, P_0)$ (label-free)")
a.set_xlabel("FGSM $\\epsilon$"); a.set_ylim(0, 1.02); a.grid(alpha=.3); a.legend(loc="upper right", frameon=False, bbox_to_anchor=(1.0, 1.0))
a.set_title("(a) MNIST ViT, corrected FGSM")
e1 = pd.read_csv(os.path.join(R, "E1_fingerprints_per_seed.csv")).groupby("attack")[[f"P{k}" for k in range(4)]].mean()
order = [("clean(benign pool)", "benign"), ("textfooler", "TextFooler"), ("deepwordbug", "DeepWordBug"), ("injection", "Injection")]
b = ax[1]; w = 0.2
for i, (k, lab) in enumerate(order):
    b.bar(np.arange(4) + (i - 1.5) * w, e1.loc[k].values, w, label=lab, color=["0.6", "C1", "C2", "C3"][i])
b.set_xticks(range(4)); b.set_xticklabels(CLS); b.set_ylabel("share of predictions"); b.grid(axis="y", alpha=.3)
b.legend(frameon=False, ncol=2); b.set_title("(b) AG News, Qwen2.5-3B, attacked articles")
fig.tight_layout(pad=0.4); fig.savefig(os.path.join(OUT, "fig_sink.pdf"))

# ---------------------------------------------------------------- Fig 2: label-only vs confidence (E7)
d = pd.read_csv(os.path.join(R, "E7_detection_all.csv")); d = d[d.n == 200]
show = [("L0_MAJ", "Majority ratio (labels)", "C4", "--", "s"), ("L0_JS", "JS divergence (labels)", "C3", "--", "^"),
        ("L0_COMBINED", "Combined label stats", "C1", "--", "v"), ("L3_MEANCONF", "Mean confidence", "C2", "-", "o")]
titles = {"textfooler": "TextFooler", "deepwordbug": "DeepWordBug", "injection": "Injection (random target)",
          "injection_fixed": "Injection (fixed target)"}
fig, ax = plt.subplots(1, 4, figsize=(W2, 1.75), sharey=True)
for a, att in zip(ax, titles):
    for det, lab, col, ls, mk in show:
        m = d[(d.attack == att) & (d.detector == det)].groupby("alpha")["AUROC_vs_normal+mild"].agg(["mean", "std"])
        a.errorbar(m.index, m["mean"], yerr=m["std"], c=col, ls=ls, marker=mk, ms=2.5, capsize=1.5, elinewidth=.6, label=lab)
    a.axhline(.5, c="k", lw=.5, ls=":"); a.set_xscale("log"); a.set_ylim(0.25, 1.02); a.grid(alpha=.3)
    a.set_title(titles[att]); a.set_xlabel("attack fraction $\\alpha$")
ax[0].set_ylabel("AUROC")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(pad=0.4, rect=(0, 0.1, 1, 1)); fig.savefig(os.path.join(OUT, "fig_detect.pdf"))

# ---------------------------------------------------------------- Fig 3: drift false alarms by surging class (E8)
dr = pd.read_csv(os.path.join(R, "E8_drift_false_alarm_by_surging_class_n200.csv"))
cc = pd.read_csv(os.path.join(R, "E8_classcond_confidence.csv")); mu = cc[cc.by == "true"].set_index("class").mean_conf
dets = [("L0_JS", "JS divergence (labels)", "C3"), ("L0_MAJ", "Majority ratio (labels)", "C4"),
        ("L3_MEANCONF", "Mean confidence", "C2"), ("L3_ADJCONF", "Class-adjusted confidence", "C0")]
fig, ax = plt.subplots(1, 3, figsize=(W2, 1.75), sharey=True)
for a, lv, lam in zip(ax, ["mild", "moderate", "severe"], [0.10, 0.25, 0.50]):
    g = dr[dr.drift == lv].groupby(["surging_class", "detector"])["false_alarm@FPR5"].mean().unstack()
    for i, (k, lab, col) in enumerate(dets):
        a.bar(np.arange(4) + (i - 1.5) * 0.2, g.loc[CLS, k].values, 0.2, color=col, label=lab)
    a.axhline(.05, c="k", lw=.6, ls="--"); a.set_ylim(0, 1.05); a.grid(axis="y", alpha=.3)
    a.set_xticks(range(4)); a.set_xticklabels([f"{c}\n({mu[c]:.3f})" for c in CLS])
    a.set_title(f"{lv} surge ($\\lambda$={lam}) of one class")
ax[0].set_ylabel("false-alarm rate")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(pad=0.4, rect=(0, 0.1, 1, 1)); fig.savefig(os.path.join(OUT, "fig_drift.pdf"))
print("figures written to", OUT)
