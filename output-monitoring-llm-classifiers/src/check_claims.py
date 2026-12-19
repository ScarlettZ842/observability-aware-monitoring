"""Check the RQ5 and Llama-replication numbers in the paper against the result CSVs (point estimates, rounded to 2 dp).

Usage: python check_claims.py [results dir]      (default: ../results)
"""
import os, sys
import pandas as pd
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
E10 = pd.read_csv(f"{R}/E10_points.csv").set_index(["condition", "level", "metric"]).estimate
E11 = pd.read_csv(f"{R}/E11_points.csv").set_index(["condition", "level", "metric"]).estimate
E12 = pd.read_csv(f"{R}/E12_points.csv").set_index(["condition", "level", "metric"]).estimate
D = ["L0_MAJ", "L0_CHI2", "MEANCONF", "C3M", "FV_KS", "FV_MMD"]
claims = [  # (source, key, value as printed in the paper)
    # Table 5 drift rows (moderate, severe) + text mild values
    *[(E10, ("drift_moderate", "avg", "FPR_" + d), v) for d, v in zip(D, [0.34, 0.89, 0.13, 0.10, 0.95, 0.81])],
    *[(E10, ("drift_severe", "avg", "FPR_" + d), v) for d, v in zip(D, [0.75, 1.00, 0.21, 0.14, 1.00, 1.00])],
    (E10, ("drift_mild", "avg", "FPR_FV_KS"), 0.28), (E10, ("drift_mild", "avg", "FPR_FV_MMD"), 0.23),
    # non-adaptive rows
    *[(E10, ("textfooler", "0.05", "AUROC_" + d), v) for d, v in zip(D, [0.59, 0.38, 0.87, 0.87, 0.39, 0.40])],
    *[(E10, ("injection_fixed", "0.2", "AUROC_" + d), v) for d, v in zip(D, [0.47, 0.58, 0.78, 0.78, 0.87, 0.57])],
    (E10, ("injection_fixed", "0.2", "DIFF_FV_KS-MEANCONF"), 0.09),
    # adaptive rows
    *[(E11, ("textfooler_ada90", "0.05", "AUROC_" + d), v) for d, v in zip(D, [0.59, 0.38, 0.56, 0.57, 0.40, 0.41])],
    *[(E11, ("textfooler_ada90", "0.2", "AUROC_" + d), v) for d, v in zip(D, [0.82, 0.52, 0.74, 0.74, 0.61, 0.54])],
    *[(E11, ("injection_ada", "0.2", "AUROC_" + d), v) for d, v in zip(D, [0.28, 0.56, 0.52, 0.46, 0.58, 0.48])],
    (E11, ("textfooler_ada90", "0.2", "Recall_MEANCONF"), 0.24), (E10, ("textfooler", "0.2", "Recall_MEANCONF"), 1.00),
    (E11, ("injection_ada", "0.2", "Recall_MEANCONF"), 0.09),
    (E10, ("deepwordbug", "0.05", "AUROC_MEANCONF"), 0.72), (E11, ("deepwordbug_ada90", "0.05", "AUROC_MEANCONF"), 0.54),
    # mix-matched rows
    *[(E12, ("textfooler_ada90_mix", "0.05", "AUROC_" + d), v) for d, v in zip(D, [0.50, 0.39, 0.58, 0.58, 0.40, 0.40])],
    *[(E12, ("textfooler_ada90_mix", "0.2", "AUROC_" + d), v) for d, v in zip(D, [0.51, 0.39, 0.78, 0.79, 0.63, 0.39])],
    *[(E12, ("injection_ada_mix", "0.2", "AUROC_" + d), v) for d, v in zip(D, [0.51, 0.39, 0.56, 0.56, 0.60, 0.40])],
    (E12, ("textfooler_ada90_reach_mix", "0.2", "AUROC_FV_KS"), 0.84),
]
bad = [(k, v, round(src[k], 2)) for src, k, v in claims if abs(round(src[k], 2) - v) > 1e-9]
print(f"{len(claims)} claims checked, {len(bad)} mismatches"); [print("  MISMATCH", b) for b in bad]

# range claims
ada = ["textfooler_ada90", "deepwordbug_ada90"]
mc = [E11[(a, l, "AUROC_MEANCONF")] for a in ada for l in ["0.05", "0.1", "0.2"]]
print("abstract 0.54-0.74 (query-based adaptive, MC):", round(min(mc), 2), round(max(mc), 2))
inj = [E11[("injection_ada", l, "AUROC_MEANCONF")] for l in ["0.05", "0.1", "0.2"]]
print("injection MC 0.51-0.52:", [round(x, 2) for x in inj])
lab = [E12[(a, l, "AUROC_" + d)] for a in [c for c in E12.index.get_level_values(0).unique() if c.endswith("_mix")] for l in ["0.05", "0.1", "0.2"] for d in ["L0_MAJ"]]
print("mix-matched majority ratio 0.50-0.52:", round(min(lab), 2), round(max(lab), 2))
rec = [E12[(a, l, "Recall_" + d)] for a in [c for c in E12.index.get_level_values(0).unique() if c.endswith("_mix")] for l in ["0.05", "0.1", "0.2"] for d in ["L0_MAJ", "L0_JS", "L0_CHI2"]]
print("mix-matched label recall ~0.05:", round(min(rec), 2), round(max(rec), 2))
a05 = max(E12[(a, "0.05", m)] for a in [c for c in E12.index.get_level_values(0).unique() if c.endswith("_mix")] for m in ["AUROC_" + d for d in D + ["L0_JS", "L0_COMBINED"]])
print("mix-matched alpha=0.05 max over all detectors (claim <=0.58):", round(a05, 3))
a05b = max(E11[(a, "0.05", "AUROC_" + d)] for a in ["textfooler_ada90", "deepwordbug_ada90", "injection_ada"] for d in D + ["L0_JS", "L0_COMBINED"])
print("adaptive alpha=0.05 max (claim <=0.60):", round(a05b, 3))

# E13: Llama drift replication (Section 5.4)
E13 = pd.read_csv(f"{R}/E13_points.csv").set_index(["condition", "level", "metric"]).estimate
ll = [(("drift_moderate", "avg", "FPR_L0_CHI2"), 0.93), (("drift_moderate", "avg", "FPR_FV_KS"), 0.97),
      (("drift_moderate", "avg", "FPR_MEANCONF"), 0.15), (("drift_moderate", "avg", "FPR_C3M"), 0.14),
      (("drift_severe", "Sci/Tech", "FPR_MEANCONF"), 0.54), (("drift_severe", "Sci/Tech", "FPR_C3M"), 0.39),
      (("normal", "-", "FPR_MEANCONF"), 0.09), (("normal", "-", "FPR_C3M"), 0.10)]
badl = [(k, v, round(E13[k], 2)) for k, v in ll if abs(round(E13[k], 2) - v) > 1e-9]
print(f"Llama: {len(ll)} claims checked, {len(badl)} mismatches", badl)
