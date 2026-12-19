#!/usr/bin/env bash
# Re-run every CPU analysis from the logs in data/ and write to out/ (results/ is not touched).
# Usage: bash run_analysis.sh          full run, same settings as the paper (the bootstraps take hours)
#        QUICK=1 bash run_analysis.sh  same point estimates, only a few bootstrap replicates (CIs not meaningful)
set -euo pipefail
cd "$(dirname "$0")/src"
OUT="$(cd .. && pwd)/out"; mkdir -p "$OUT"
E1=../data/e1_logs; E11=../data/e11_logs; PROCS="${PROCS:-2}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
B6=500; B9=200; B10=100
if [ "${QUICK:-0}" = 1 ]; then B6=10; B9=4; B10=4; fi

python3 e0_analysis.py             --logs ../data/e0_out --out "$OUT"
python3 e2_e4_analysis.py          --logs $E1 --out "$OUT"      # E1-E4
python3 e7_confidence.py           --logs $E1 --out "$OUT"      # E7
python3 e5_paired.py               --logs $E1 --out "$OUT"      # E5, E7-paired
python3 e8_classcond_power.py      --logs $E1 --out "$OUT"      # E8
python3 e8_baseline_means_check.py --logs $E1 --out "$OUT"
python3 e6v2_bootstrap.py          --logs $E1 --out "$OUT" --B $B6 --M 10 --procs "$PROCS"
python3 e9_c3m_triage.py           --logs $E1 --out "$OUT" --B $B9 --M 5 --nw 200 --procs "$PROCS"
COMMON=(--code . --logs "$E1" --out "$OUT" --M 5 --B "$B10" --nw 200 --procs "$PROCS")
python3 e10_fullvec_hc.py   "${COMMON[@]}"
python3 e11_analysis.py     "${COMMON[@]}" --extra_logs $E11 --only_extra
python3 e12_mixmatched.py   "${COMMON[@]}" --extra_logs $E11 --only_extra --mix_only
python3 e13_llama_drift.py  "${COMMON[@]}"
python3 e14_e15_summary.py --data ../data --out "$OUT"      # E14, E15
python3 check_claims.py "$OUT"
