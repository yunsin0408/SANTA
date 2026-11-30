#!/bin/bash
# Usage: bash experiments/16_ast_branch/run.sh <variant> [GPU] [SEED]
# AdvTest finetuning with santa_ft.py from exp 12 ft_temp005's pretraining (CodeT5 + Poincare, seed 42), test on AdvTest
# test with the dev-best epoch. Variants: full (control: ft_temp005 in this loop), ast_hyp, ast_flat (see santa_ft.py and README.md).
# Results -> results/16_ast_branch/<variant>[_s<SEED>]/{dev_history.json,eval_test.json}; logs runs/xml/santa_ft_logs/.
set -e
SANTA="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$SANTA"
V=${1:?variant}; export CUDA_VISIBLE_DEVICES=${2:-0}; SEED=${3:-42}
TAG=$V; [[ $SEED != 42 ]] && TAG=${V}_s$SEED
PY="$SANTA/.venv/bin/python -W ignore"; export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=$SANTA/runs/xml/santa_ft/16_ast_branch/$TAG; R=$SANTA/results/16_ast_branch/$TAG; L=$SANTA/runs/xml/santa_ft_logs
mkdir -p $R $L
for try in 1 2 3 4 5; do   # shared GPUs: on failure (OOM) wait for memory, then resume from last.pt
  $PY santa_ft.py --variant $V --out $OUT --seed $SEED >> $L/16_ast_branch.$TAG.train.log 2>&1 && break
  echo "[$(date)] attempt $try failed"; [[ $try == 5 ]] && exit 1
  until (( $(nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=memory.free --format=csv,noheader,nounits) >= 30000 )); do sleep 120; done
done
cp $OUT/dev_history.json $R/
[[ -f $R/eval_test.json ]] || $PY santa_ft.py --variant $V --eval_only $OUT/best.pt --split test \
  --results $R/eval_test.json >> $L/16_ast_branch.$TAG.test.log 2>&1
echo "[$(date)] DONE $TAG"; cat $R/eval_test.json
