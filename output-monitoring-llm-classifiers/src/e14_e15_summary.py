"""E14/E15: attack-level summary computed from the logs (no GPU).

E14  the three E1 attacks run directly against Llama-3.2-3B-Instruct
E15  (a) adaptive attacks on Qwen2.5-3B: confidence target 0.95 (_ada95), or the per-class C3M baseline mu_k (_c3m)
     (b) the E1 adversarial texts re-scored under the two other prompt variants (v1_plain, v2_described)

Usage: python e14_e15_summary.py --data ../data --out <dir>
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


def read(fp):
    d = pd.DataFrame([json.loads(l) for l in open(fp) if l.strip().endswith("}")])
    d["conf"] = d.adv_probs.apply(max)
    return d


rows = []
for exp, folder in [("E14", "e14_llama_logs"), ("E15", "e15_logs")]:
    for fp in sorted(glob.glob(f"{a.data}/{folder}/attacks_*.jsonl")):
        d = read(fp)
        rows.append({"experiment": exp, "model": d.model[0], "attack": d.attack[0], "n": len(d), "ASR": d.success.mean(),
                     "conf_if_success": d.conf[d.success].mean(), "mean_queries": d.n_queries.mean(),
                     "reached_target": d.reached_kappa.mean() if "reached_kappa" in d else np.nan})
t = pd.DataFrame(rows).round(4)
t.to_csv(f"{a.out}/E14_E15_attack_summary.csv", index=False)
print(t.to_string(index=False))

rows = []
for fp in sorted(glob.glob(f"{a.data}/e15_logs/transfer_*.jsonl")):
    d = read(fp)
    d["success"] = (d.adv_pred != d.true_label) & ((d.attack != "injection") | (d.adv_pred == d.target_label))
    c = pd.read_csv(f"{a.data}/e15_logs/clean_{d.model[0]}.csv")
    for k, g in d.groupby("attack"):
        rows.append({"prompt_variant": d.model[0].split("-")[-1], "clean_accuracy": (c.pred == c.true_label).mean(),
                     "attack": k, "n": len(g), "ASR": g.success.mean()})
t = pd.DataFrame(rows).round(4)
t.to_csv(f"{a.out}/E15_prompt_variant_transfer.csv", index=False)
print(t.to_string(index=False))
