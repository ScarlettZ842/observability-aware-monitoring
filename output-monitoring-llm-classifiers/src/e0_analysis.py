"""E0 (CPU part): metrics and figure from the confusion matrices saved by notebooks/E0_fgsm_rerun.ipynb.

Same code as the last cell of that notebook, so the table and figure can be rebuilt without a GPU.

Usage: python e0_analysis.py --logs ../data/e0_out --out <dir>
"""
import argparse, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e0_metrics import analyse_series, plot_summary

ap = argparse.ArgumentParser()
ap.add_argument("--logs", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
z = np.load(f"{a.logs}/e0_mnist_vit_fixed.npz")
s, _ = analyse_series(list(z["cms"]), list(z["eps"]))
s.to_csv(f"{a.out}/E0_mnist_summary.csv", index=False)
plot_summary({"MNIST-ViT": s}, f"{a.out}/Fig0_E0_mnist_vit_fixed.png", "2022 ViT checkpoints, corrected FGSM")
print(s.round(3).to_string(index=False))
