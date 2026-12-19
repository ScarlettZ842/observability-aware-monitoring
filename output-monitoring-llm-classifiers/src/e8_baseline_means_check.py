"""E8 check: the per-class baseline means mu_k used by C3M come from the BASE split only (size and standard error).

Usage: python e8_baseline_means_check.py --logs <e1 logs> --out <dir>
"""
import argparse, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e7_confidence import load
from e8_classcond_power import PoolsAdj, LAB

ap = argparse.ArgumentParser()
ap.add_argument("--logs", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
clean, att, splits = load(a.logs, "qwen2.5-3b")
rows = []
for s in sorted(int(x) for x in splits["pools"]):
    P = PoolsAdj(clean, att, splits, s)
    for k, g in P.base.groupby("pred"):
        rows.append({"seed": s, "pred_class": LAB[k], "n_base": len(g), "mu": g.maxp.mean(),
                     "SE_mu": g.maxp.std() / np.sqrt(len(g)), "mu_used_in_detector": P.mu_pred[k]})
t = pd.DataFrame(rows).round(4)
t.to_csv(f"{a.out}/E8_adjconf_baseline_means_check.csv", index=False)
print(t.to_string(index=False))
