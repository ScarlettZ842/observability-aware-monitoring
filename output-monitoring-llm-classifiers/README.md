# Labels Are Not Enough: Observability-Aware Adversarial Monitoring for LLM Classification Services

Code, logs and results for the paper. The experiments ask what a defender can conclude about an attack on an LLM
classifier when only its outputs are visible: predicted labels, one confidence value, or the full label-probability vector.

- **Task:** zero-shot AG News classification (4 classes, 7,600 test articles)
- **Models:** Qwen2.5-3B-Instruct (attacked), Llama-3.2-3B-Instruct (transfer and drift replication)
- **Attacks:** TextFooler, DeepWordBug, prompt injection, and confidence-aware versions of all three

## Layout

| Path | Contents |
|---|---|
| `notebooks/` | Colab notebooks that need a GPU (E0, E1 + E4, E11) |
| `src/` | CPU analysis scripts, paper figures, number check |
| `data/` | Logs written by the notebooks; input of the analysis |
| `results/` | Result tables (CSV) and diagnostic plots |
| `figures/` | Figures written by `src/make_figures.py` |
| `legacy_2022/` | Earlier image-classification notebooks; background for E0 |

## Quick start (no GPU)

```bash
pip install -r requirements.txt
python src/check_claims.py          # compares numbers printed in the paper with results/ (seconds)
python src/make_figures.py          # rebuilds figures/ from results/
QUICK=1 bash run_analysis.sh        # recomputes all point estimates from data/ into out/ (~17 min, 2 cores)
bash run_analysis.sh                # full run including the bootstrap intervals (hours)
```

With `QUICK=1` the confidence-interval columns are not meaningful, because only a few bootstrap replicates are drawn.

## Experiments

| ID | Question | Code | Main output in `results/` |
|---|---|---|---|
| E0 | Corrected FGSM on a 2022 MNIST ViT | `notebooks/E0_fgsm_rerun.ipynb`, `src/e0_analysis.py` | `E0_mnist_summary.csv` |
| E1 | Output fingerprints of each attack | `notebooks/E1_E4_llm_attacks.ipynb`, `src/e2_e4_analysis.py` | `E1_fingerprints_*.csv` |
| E2 | Label-only detection, drift false alarms, delay | `src/e2_e4_analysis.py` | `E2_*.csv`, `Table2_detection_n200.csv` |
| E3 | Attack-family attribution | `src/e2_e4_analysis.py` | `E3_*.csv` |
| E4 | Transfer to a second model, unseen attack family | `notebooks/E1_E4_llm_attacks.ipynb` (section 8), `src/e2_e4_analysis.py` | `E4_*.csv` |
| E5 | Benign class priors that reproduce attacked label distributions | `src/e5_paired.py` | `E5_observational_equivalence.csv` |
| E6 | Bootstrap intervals, confidence vs. label-only | `src/e6v2_bootstrap.py` | `E6v2_*` |
| E7 | Confidence-based detection; paired before/after confidence | `src/e7_confidence.py`, `src/e5_paired.py` | `E7_*.csv`, `Table_E7_n200.csv` |
| E8 | Per-class confidence, drift by class, power | `src/e8_classcond_power.py`, `src/e8_baseline_means_check.py` | `E8_*.csv` |
| E9 | Class-conditional confidence monitoring (C3M) and alarm tiers | `src/e9_c3m_triage.py` | `E9_c3m_triage_bootstrap.csv` |
| E10 | Full-vector monitors (KS, MMD); high-confidence proxy | `src/e10_fullvec_hc.py` | `E10_*.csv` |
| E11 | Confidence-aware adaptive attacks | `notebooks/E11_adaptive_attacks.ipynb`, `src/e11_analysis.py` | `E11_*.csv` |
| E12 | Attacker that also matches the benign label mix | `src/e12_mixmatched.py` | `E12_*.csv` |
| E13 | Drift replication on Llama-3.2-3B | `src/e13_llama_drift.py` | `E13_*.csv` |
| E14 | The three E1 attacks run directly on Llama-3.2-3B | logs only, `src/e14_e15_summary.py` | `E14_E15_attack_summary.csv` |
| E15 | Attacks aimed at confidence 0.95 or at the C3M baseline; other prompt variants | logs only, `src/e14_e15_summary.py` | `E14_E15_attack_summary.csv`, `E15_prompt_variant_transfer.csv` |

The GPU notebooks that produced the E14 and E15 logs are not in this repository yet. The run settings are in
`data/e14_llama_logs/e14_config.json` and `data/e15_logs/e15_config.json`.

In E10–E13 the metrics are `AUROC_*` (against normal + mild drift), `AUROCnorm_*` (against normal only), and
`Recall_*` / `FPR_*` at the threshold calibrated to 5% false alarms. Intervals are basic bootstrap intervals and may
leave [0, 1].

## Re-running the GPU notebooks

Open a notebook in Colab, choose a T4 GPU and run it from top to bottom. The notebooks are self-contained: they write
their own library files with `%%writefile`. `src/e1_lib.py` and `src/e11_lib.py` are the same files, kept here for reading.

1. **E1 + E4** (`E1_E4_llm_attacks.ipynb`). Run once with `SMOKE_TEST = True`, then set it to `False`. Output goes to
   `MyDrive/ICISSP2027/e1_logs_v2/` (here: `data/e1_logs/`). After a disconnect, run all cells again; finished samples
   are skipped. Section 8 needs access to the gated Llama model and an `HF_TOKEN`. Do not commit the token.
2. **E11** (`E11_adaptive_attacks.ipynb`). Needs the E1 output folder. Same smoke-test switch.
   Output: `e11_logs/` (here: `data/e11_logs/`).
3. **E0** (`E0_fgsm_rerun.ipynb`). Needs `checkpoint3(MNIST).pth` (61 MB, not in this repository), which
   `legacy_2022/MNIST_ViT_Training_Evaluation.ipynb` trains and saves as `checkpoint3.pth`. Set `CKPT_DIR` accordingly.

If fp16 gives NaN, set `DTYPE = "float32"`; if memory runs out, lower `BATCH` to 16.

## Log format

- `clean_<model>.csv`: `sample_id, true_label, pred, p0..p3, label_mass`
- `attacks_<model>_<attack>.jsonl`: one attacked article per line (adversarial text, prediction, probabilities, success, queries)
- `transfer_<model>.jsonl`: predictions of the second model on the same adversarial texts
- `splits.json`: attack pools per seed and the benign pool; `prompt.json`: the frozen prompt variant

Labels: 0 World, 1 Sports, 2 Business, 3 Sci/Tech.

## About `legacy_2022/`

These notebooks are kept with their original outputs for provenance. Their FGSM evaluation has known errors
(the normalised image is clamped to [0, 1], the model is never switched to `eval()` mode, and most notebooks shift
epsilon by 0.05). Use E0 for corrected MNIST numbers.

## Third-party material

- The ViT/ResNet code in `legacy_2022/` and in the `vit_2022.py` cell of E0 is based on
  [ra1ph2/Vision-Transformer](https://github.com/ra1ph2/Vision-Transformer).
- The logs contain modified AG News articles; the dataset's own terms apply.
- TextFooler and DeepWordBug are run through [TextAttack](https://github.com/QData/TextAttack).
